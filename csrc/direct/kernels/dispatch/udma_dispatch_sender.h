#pragma once

#include "kernels/common/udma_shared_sender.h"
#include "common/types.h"
#include "kernels/dispatch/udma_dispatch_output.h"
#include "utils/debug/asc_assert.h"

namespace ascend_deepep::udma {
inline constexpr uint32_t kDispatchBasesOffset = kSenderScratchBytes;
inline constexpr uint32_t kDispatchEpochOffset = kDispatchBasesOffset + kMaxPeers * kOutputRecordBytes;
inline constexpr uint32_t kDispatchSenderBytes = kDispatchEpochOffset + 32 + kDispatchSavedIndexBytes;
static_assert(kDispatchSenderBytes % 32 == 0);

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
// span[3]: low 32 bits are the first logical field, bit 32 selects UB indices,
// bit 33 marks saved indices, and bits 40..47 hold the first gathered WQEBB.
// GM spans remain available for token scheduling.
inline constexpr uint32_t kDispatchSpanBlockShift = 40U;

// A WRITE occupies ceil((48 + 16 * entries) / 64) WQEBBs. Each group
// consumes at most one block per input row, including a one-row tail.
__aicore__ inline void CountDispatchSgeSpan(uint32_t rows, uint32_t max_sges,
    uint32_t& wqes, uint32_t& blocks)
{
    const uint32_t groups = rows >> (max_sges == 4U ? 2U : 3U);
    const uint32_t tail = rows & (max_sges - 1U);
    wqes += groups + (tail != 0U);
    blocks += groups * ((max_sges + 6U) / 4U) + (tail ? (tail + 6U) / 4U : 0U);
}

template <uint32_t MaxSges>
__simt_vf__ __launch_bounds__(32) inline void BuildDispatchWqes(
    __ubuf__ uint64_t* wqes, __ubuf__ uint64_t* spans, __ubuf__ uint64_t* headers, __ubuf__ uint64_t* remote_bases,
    uint64_t x, uint64_t scales, uint32_t x_bytes, uint32_t scale_bytes,
    uint32_t tokens, uint32_t fields, uint32_t span_count, uint32_t count)
{
    const uint32_t i = threadIdx.x;
    if (i >= count)
        return;
    static_assert(MaxSges == 1U || MaxSges == 4U || MaxSges == 8U);
    if (!span_count || (fields != 1U && fields != 2U) || (MaxSges > 1U && fields != 1U)) {
        __asc_simt_vf::__trap();
        return;
    }
    // The common single-span batch needs no lookup. Multi-span starts are
    // strictly increasing, so find the owner without scanning every span.
    uint32_t first = 0, last = span_count;
    while (first + 1U < last) {
        const uint32_t mid = first + (last - first) / 2U;
        if (static_cast<uint32_t>(spans[mid * 4U + 3U]) <= i)
            first = mid;
        else
            last = mid;
    }
    auto* span = spans + first * 4U;
    const uint32_t begin = static_cast<uint32_t>(span[3]);
    const uint32_t length = static_cast<uint32_t>(span[1] >> 32U);
    if (i < begin || i - begin >= length) {
        __asc_simt_vf::__trap();
        return;
    }
    const uint32_t peer = static_cast<uint32_t>(span[2]);
    const uint32_t position = static_cast<uint32_t>(span[2] >> 32U) + i - begin;
    const uint32_t index = position >> (fields - 1U);
    const uint64_t row = uint64_t(static_cast<uint32_t>(span[1])) + index;
    const int32_t token = (span[3] & (uint64_t{1} << 32U)) ?
        reinterpret_cast<const __ubuf__ int32_t*>(span[0])[index] :
        reinterpret_cast<const __gm__ int32_t*>(span[0])[index];
    if (token < 0 || static_cast<uint32_t>(token) >= tokens) {
        __asc_simt_vf::__trap();
        return;
    }
    const bool scale = fields == 2U && (position & 1U);
    const uint32_t bytes = scale ? scale_bytes : x_bytes;
    auto* output = remote_bases + peer * kOutputRecordWords;
    if (uint64_t(row) >= output[2]) {
        __asc_simt_vf::__trap();
        return;
    }
    uint32_t block = i, member = 0, entries = 1;
    if constexpr (MaxSges > 1U) {
        // One lane writes each SGE. Only its group leader writes the SQE,
        // using the absolute remote address of that group's first row.
        const uint32_t offset = i - begin;
        member = offset % MaxSges;
        const uint32_t left = length - (offset - member);
        entries = left < MaxSges ? left : MaxSges;
        block = uint32_t(span[3] >> kDispatchSpanBlockShift) + (offset / MaxSges) * ((MaxSges + 6U) / 4U);
    }
    auto* wqe = wqes + block * 8U;
    if (!member) {
        auto* header = headers + peer * 2U * 8U;
        wqe[0] = header[0];
        // DW2[31:24] carries sge_num. Preserve TPN and the adjacent DW3.
        wqe[1] = MaxSges == 1U ? header[1] :
            ((header[1] & ~(uint64_t{0xff} << 24U)) | (uint64_t(entries) << 24U));
        wqe[2] = header[2];
        wqe[3] = header[3];
        wqe[4] = header[4];
        wqe[5] = output[scale ? 1 : 0] + row * bytes;
    }
    wqe[6U + member * 2U] = bytes;
    wqe[7U + member * 2U] = (scale ? scales : x) + uint64_t(token) * bytes;
}

template <uint32_t Capacity = kMaxPeers, uint32_t Qps = 1, class Trace = DisabledDispatchDeviceTrace>
class DispatchSenderT : public SenderT<Capacity, Qps, Trace> {
    using Base = SenderT<Capacity, Qps, Trace>;
    using Base::scratch_; using Base::count_; using Base::peers_; using Base::qp_;
    using Base::active_state_; using Base::last_;
    static constexpr uint32_t kDispatchBasesOffset = kHeadersOffset + Capacity * Qps * 2U * kWqeBytes;
    static constexpr uint32_t kDispatchEpochOffset = kDispatchBasesOffset + Capacity * Qps * kOutputRecordBytes;
    static constexpr uint32_t kSavedIndicesOffset = kDispatchEpochOffset + 32U;
public:
    __aicore__ DispatchSenderT(
        const DispatchTilingData& td, uint32_t core, AscendC::LocalTensor<uint8_t> scratch, GM_ADDR workspace, GM_ADDR x,
        GM_ADDR scales, uint32_t peer_start = UINT32_MAX, uint32_t rotation = 0)
        : Base(td.rank, td.world_size, core,
              peer_start == UINT32_MAX ? td.udma_peers_per_worker : kMaxPeers,
              reinterpret_cast<__ubuf__ uint8_t*>(scratch.GetPhyAddr()), workspace, peer_start, rotation, td.udma_peer_order, td.udma_ranks_per_group,
              peer_start == UINT32_MAX ? td.udma_workers_per_peer : 1U),
          td_(td),
          x_(reinterpret_cast<uint64_t>(x)),
          scales_(reinterpret_cast<uint64_t>(scales))
    {
        auto* bases = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kDispatchBasesOffset);
        if (!td.udma_output_control) {
            // Internal staging baseline. Native UDMA calls require the
            // mailbox; no public option can skip publication accidentally.
            for (uint32_t lane = 0; lane < Qps; ++lane)
                for (uint32_t i = 0; i < count_; ++i) {
                    const uint32_t p = lane * Capacity + i;
                    bases[p * kOutputRecordWords] = peers_[p].remote_base + td.x_buffer_offset;
                    bases[p * kOutputRecordWords + 1] = peers_[p].remote_base + td.x_scales_buffer_offset;
                    bases[p * kOutputRecordWords + 2] = UINT32_MAX;
                }
            return;
        }
        if (count_ == 0)
            return;
        AscendC::GlobalTensor<uint8_t> control;
        control.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(td.udma_output_control));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        AscendC::DataCopyPad(scratch[kDispatchEpochOffset], control,
            AscendC::DataCopyExtParams{1, 32, 0, 0, 0},
            AscendC::DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        for (uint32_t lane = 0; lane < Qps; ++lane)
            for (uint32_t i = 0; i < count_; ++i) {
                const uint32_t p = lane * Capacity + i;
                AscendC::DataCopyPad(scratch[kDispatchBasesOffset + p * kOutputRecordBytes],
                    control[OutputRecordOffset(peers_[p].peer)],
                    AscendC::DataCopyExtParams{1, kOutputRecordBytes, 0, 0, 0},
                    AscendC::DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
        const uint64_t epoch = *reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kDispatchEpochOffset);
        const uint64_t x_bytes = uint64_t(td.hidden) * td.x_element_bytes;
        const uint64_t scale_bytes = td.has_x_scales ? uint64_t(td.num_scales) * td.scale_element_bytes : 0;
        for (uint32_t lane = 0; lane < Qps; ++lane)
            for (uint32_t i = 0; i < count_; ++i) {
                const uint32_t p = lane * Capacity + i;
                auto* out = bases + p * kOutputRecordWords;
                if (!epoch || out[kOutputEpochWord] != epoch || out[2] > UINT32_MAX ||
                    out[3] != x_bytes || out[4] != scale_bytes || (out[2] && !out[0]) ||
                    (out[2] && scale_bytes && !out[1]) ||
                    out[0] > UINT64_MAX - out[2] * x_bytes || out[1] > UINT64_MAX - out[2] * scale_bytes ||
                    (td.metadata_direct_output &&
                        (!ValidMetadataOutput(out[kOutputSrcWord], uint32_t(out[2]), !td.cached_mode ? sizeof(int32_t) : 0U) ||
                         !ValidMetadataOutput(out[kOutputWeightWord], uint32_t(out[2]), td.has_topk_weights ? td.num_topk * sizeof(float) : 0U) ||
                         !ValidMetadataOutput(out[kOutputTopkWord], uint32_t(out[2]), !td.omit_topk_output ? td.num_topk * sizeof(topk_idx_t) : 0U)))) {
                    AscendC::printf("dispatch output descriptor mismatch rank=%u peer=%u epoch=%llu remote=%llu\n",
                        td.rank, peers_[p].peer, static_cast<unsigned long long>(epoch),
                        static_cast<unsigned long long>(out[kOutputEpochWord]));
                    trap();
                }
            }
    }

    __aicore__ uint32_t PutRows(uint32_t p, const __gm__ int32_t* indices, uint32_t row, uint32_t field, uint32_t count)
    {
        return PutRowsImpl(p, reinterpret_cast<uint64_t>(indices), row, field, count, false);
    }

    __aicore__ uint32_t PutRowsUb(uint32_t p, const __ubuf__ int32_t* indices, uint32_t row, uint32_t field, uint32_t count)
    {
        return PutRowsImpl(p, reinterpret_cast<uint64_t>(indices), row, field, count, true);
    }

    // Preserve only unbuilt UB spans before any list-window overwrite. No SQ
    // flush is introduced: visits and partial batches can cross windows/channels.
    // Batches admit at most 32 logical fields, hence 32 saved indices suffice.
    __aicore__ void PreserveIndices()
    {
        auto* spans = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kRequestsOffset);
        auto* saved = reinterpret_cast<__ubuf__ int32_t*>(scratch_ + kSavedIndicesOffset);
        const uint32_t fields = td_.has_x_scales && td_.num_scales != 0 && td_.scale_element_bytes != 0 && !td_.packed_peer_scales ? 2U : 1U;
        for (uint32_t s = 0; s < spans_; ++s) {
            auto* span = spans + s * 4U;
            if (((span[3] >> 32U) & 3U) != 1U) continue;
            const uint32_t field = static_cast<uint32_t>(span[2] >> 32U);
            const uint32_t count = static_cast<uint32_t>(span[1] >> 32U);
            const uint32_t tokens = (field + count + fields - 1U) / fields;
            if (saved_indices_ + tokens > kBatchWqes) { trap(); return; }
            auto* indices = reinterpret_cast<const __ubuf__ int32_t*>(span[0]);
            // At most 31 live indices at a refill, not a payload-sized scalar copy.
            for (uint32_t t = 0; t < tokens; ++t) saved[saved_indices_ + t] = indices[t];
            span[0] = reinterpret_cast<uint64_t>(saved + saved_indices_);
            span[3] |= uint64_t{1} << 33U;
            saved_indices_ += tokens;
        }
    }

    __aicore__ uint32_t PutRowsImpl(uint32_t p, uint64_t indices, uint32_t row, uint32_t field, uint32_t count, bool ub_indices)
    {
        p = Base::QueuePeer(p);
        if (rows_pending_ && active_state_ != peers_[p].state) {
            Base::TraceCount(Trace::StateFlushes);
            Flush();
        }
        if (!rows_pending_) {
            active_state_ = peers_[p].state;
            Base::Admit(p);
        }
        const uint64_t prepared = Base::TraceNow();
        const uint32_t n = count < kBatchWqes - rows_pending_ ? count : kBatchWqes - rows_pending_;
        auto* span = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kRequestsOffset) + spans_ * 4U;
        span[0] = indices;
        span[1] = uint64_t(row) | (uint64_t(n) << 32U);
        span[2] = uint64_t(p) | (uint64_t(field) << 32U);
        span[3] = uint64_t(rows_pending_) | (uint64_t(ub_indices) << 32U);
        if (td_.dispatch_payload_sges > 1U) {
            span[3] |= uint64_t(sge_blocks_) << kDispatchSpanBlockShift;
            CountDispatchSgeSpan(n, td_.dispatch_payload_sges, sge_wqes_, sge_blocks_);
        }
        ++spans_;
        rows_pending_ += n;
        last_ = p;
        Base::TraceAdd(Trace::DescriptorCycles, prepared);
        if (rows_pending_ == kBatchWqes)
            Flush();
        return n;
    }

    __aicore__ void Flush()
    {
        if (!rows_pending_)
            return;
        const uint64_t built = Base::TraceNow();
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
        uint32_t wqes = rows_pending_, blocks = rows_pending_;
        if (td_.dispatch_payload_sges > 1U) {
            wqes = sge_wqes_;
            blocks = sge_blocks_;
            if (td_.dispatch_payload_sges == 4U) BuildBatch<4U>(1U);
            else BuildBatch<8U>(1U);
        } else {
            BuildBatch<1U>(td_.has_x_scales && td_.num_scales && td_.scale_element_bytes && !td_.packed_peer_scales ? 2U : 1U);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
        Base::FinishWqeBuild(built);
        Base::SubmitWqeBlocks(wqes, blocks, spans_, false);
        rows_pending_ = 0;
        spans_ = 0;
        saved_indices_ = 0;
        sge_wqes_ = sge_blocks_ = 0;
    }

    // One visit is at most udma_wqes_per_visit logical fields for one peer.
    // Baseline Qps=1 keeps its original batching, with no extra flush.
    __aicore__ void BeginVisit(uint32_t p)
    {
        if constexpr (Qps == 2) {
            if (rows_pending_) Base::TraceCount(Trace::QpFlushes);
            Flush();
            Base::SelectQp(next_qp_[p]);
            next_qp_[p] ^= 1U;
        }
    }

    // Compact scales use the payload SQ and its terminal completion marker.
    __aicore__ void PutPackedScales(uint32_t p, uint32_t first, uint32_t count, uint32_t rank_base)
    {
        if (!count) return;
        Flush();
        p = Base::QueuePeer(p);
        const uint64_t bytes = uint64_t(td_.num_scales) * td_.scale_element_bytes;
        const uint64_t row = uint64_t(rank_base) + first;
        auto* output = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kDispatchBasesOffset) + p * kOutputRecordWords;
        if (uint64_t(first) + count > td_.num_tokens || row + count > output[2] ||
            uint64_t(count) * bytes > UINT32_MAX) { trap(); return; }
        active_state_ = peers_[p].state;
        Base::Admit(p);
        auto* request = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kRequestsOffset);
        request[0] = output[1] + row * bytes;
        request[1] = td_.packed_peer_scales + (uint64_t(peers_[p].peer) * td_.num_tokens + first) * bytes;
        request[2] = uint64_t(count) * bytes;
        request[3] = p;
        last_ = p;
        Base::pending_ = 1;
        Base::Flush();
    }

    __aicore__ void Publish(GM_ADDR base, uint64_t offset, uint32_t rank, uint32_t worker = 0)
    {
        Flush();
        Base::Publish(base, offset, rank, worker);
    }

    // Caller drains payload spans once before these channel/field descriptors
    // reuse the request UB. The shared BuildWqes uses one SIMT thread per descriptor;
    // the SDK owns SQ credits, doorbells and completion on the same payload QP.
    __aicore__ void PutChannelField(uint32_t p, GM_ADDR workspace, uint64_t dst_offset,
        uint64_t source, uint32_t bytes)
    {
        Base::Put(p, workspace + dst_offset, reinterpret_cast<__gm__ uint8_t*>(source), bytes);
    }

    __aicore__ void PutChannelOutput(uint32_t p, uint32_t field, uint64_t row, uint64_t source, uint32_t count)
    {
        const uint32_t queue = Base::QueuePeer(p);
        auto* output = reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kDispatchBasesOffset) + queue * kOutputRecordWords;
        const uint32_t width = field == kOutputSrcWord ? sizeof(int32_t) :
            td_.num_topk * (field == kOutputTopkWord ? sizeof(topk_idx_t) : sizeof(float));
        if ((field != kOutputSrcWord && field != kOutputWeightWord && field != kOutputTopkWord) || row > output[2] ||
            count > output[2] - row || uint64_t(count) * width > UINT32_MAX || (count && !output[field])) {
            trap(); return;
        }
        Base::PutAbsolute(p, output[field] + row * width, reinterpret_cast<__gm__ uint8_t*>(source), count * width);
    }

private:
    template <uint32_t MaxSges>
    __aicore__ void BuildBatch(uint32_t fields)
    {
        asc_vf_call<BuildDispatchWqes<MaxSges>>(
            dim3(32), reinterpret_cast<__ubuf__ uint64_t*>(scratch_),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kRequestsOffset),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kHeadersOffset),
            reinterpret_cast<__ubuf__ uint64_t*>(scratch_ + kDispatchBasesOffset), x_, scales_,
            td_.hidden * td_.x_element_bytes, td_.num_scales * td_.scale_element_bytes,
            td_.num_tokens, fields, spans_, rows_pending_);
    }

    const DispatchTilingData& td_;
    uint64_t x_, scales_;
    uint32_t rows_pending_ = 0, spans_ = 0, saved_indices_ = 0;
    uint32_t sge_wqes_ = 0, sge_blocks_ = 0;
    uint32_t next_qp_[Qps == 2 ? Capacity : 1]{};
};
using DispatchSender = DispatchSenderT<>;
#endif
} // namespace ascend_deepep::udma
