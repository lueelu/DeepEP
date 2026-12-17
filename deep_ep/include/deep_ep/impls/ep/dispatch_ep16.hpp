// Copyright (c) 2026, Lu Lu
// EP16 56-AIV 2x8P URMA + RDMA (13% cross-zone offload) + MEM 2nd-hop Dispatch kernel.
// Adapted from TileXR `codex/ep16-full-clock-sync` onto DeepEP SHMEM (MTE|UDMA|ROCE)
// with 3-bank lazy cleanup, generalized shapes (FP8 & Shared Smooth INT8), and Pair8 handle.
#pragma once

#include <cstdint>

#include <c_api/cache_ctrl/cache_ctrl.h>
#include <c_api/defs/defs.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_broadcast.h>
#include <c_api/reg_compute/compute/reg_compare.h>
#include <c_api/reg_compute/compute/reg_gather.h>
#include <c_api/reg_compute/compute/reg_histogram.h>
#include <c_api/reg_compute/compute/reg_index.h>
#include <c_api/reg_compute/compute/reg_logic.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/compute/reg_permute_sel.h>
#include <c_api/reg_compute/compute/reg_reduce.h>
#include <c_api/reg_compute/gather/ub_gather.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/scatter/ub_scatter.h>
#include <c_api/reg_compute/store/storealign.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>

#include <deep_ep/comm/rdma.hpp>
#include <deep_ep/comm/udma_sgl.hpp>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <deep_ep/layout/ep/ep16_rdma_state.hpp>

namespace deep_ep {

__simd_vf__ inline void ep16_fill_words_vf(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words) {
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

// Disjoint retired-bank cleanup across 56 cores:
// - 16 URMA cores (urma_idx 0..15): reset retired mirror[0..old_paired_bs-1] URMA probes.
// - 16 Receiver cores (receiver 0..15): reset retired recv[source=receiver][token] URMA probes + RDMA flag
//   for active bits in retired count_recv[receiver].card_bitmap (skipping source==rank).
// - Receiver 16 (core 48): reset retired count_recv[0..15] (16), count_relay[0..7] (8), and
//   plan_inbox[0..ceil(old_paired_bs/7)-1] leading 32B probes (leaving CountFrame bodies immutable).
template <class L>
class WorkspaceCleanup {
    __gm__ uint8_t* local_;
    const layout::EPWorkspaceLayout<L>& mem_;
    __ubuf__ typename L::DispatchUBLayout* ub_;
    uint32_t core_, rank_, source_ = 0U, cursor_ = 0U, end_ = 0U;
    uint32_t role_ = 0U;  // 0=none, 1=mirror, 2=recv, 3=controls
    bool bitmap_loaded_ = false;

public:
    __aicore__ inline void reset_mirror_slot(layout::TokenLayout<> token, __ubuf__ uint8_t* reset) {
        asc_copy_ub2gm_align(token.template get_probe_ptr<__gm__ uint8_t>(0U), reset, L::kPayloadProbeCount, 32U,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, 512U, 32U);
    }

    __aicore__ inline void reset_recv_slot(layout::TokenLayout<> token, __ubuf__ uint8_t* reset) {
        reset_mirror_slot(token, reset);
        asc_copy_ub2gm_align(math::advance_ptr<__gm__ uint8_t>(token.template get_base_ptr<__gm__ uint8_t>(),
                                                               L::kRdmaFlagOffset),
                             reset, 1U, 32U, asc_store_l2_cache_mode::NOTALLOC_CLEAN, 32U, 32U);
    }

    __aicore__ inline WorkspaceCleanup(__gm__ uint8_t* local, const layout::EPWorkspaceLayout<L>& mem, uint32_t rank,
                                       uint32_t core, __ubuf__ typename L::DispatchUBLayout* ub)
        : local_(local), mem_(mem), ub_(ub), core_(core), rank_(rank) {
        if (is_urma_sender(core)) {
            const uint32_t u = Ep16UrmaWorkerIndex(core);
            role_ = 1U;
            source_ = ep16_rdma::PairedRank(rank);
            cursor_ = L::kCapacity * u / kSenderCount;
            end_ = L::kCapacity * (u + 1U) / kSenderCount;
        } else if (core >= kReceiverBegin && core < kCountProducerEnd) {
            const uint32_t src = core - kReceiverBegin;
            if (src != rank) {
                role_ = 2U;
                source_ = src;
                cursor_ = 0U;
                end_ = L::kCapacity;
            }
        } else if (core == kCountProducerEnd) {
            role_ = 3U;
            source_ = ep16_rdma::PairedRank(rank);
            cursor_ = 0U;
            end_ = kEp16CountFramesTotal + uint32_t(kPlanAreaBytes / 512U);
        }
        if (role_ != 0U && cursor_ < end_) {
            ep16_fill_words_vf(ub_->reset_pattern[0], kEp16TokenSentinel, L::kTokenProbeCount * 8U);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
        }
    }

    __aicore__ inline bool step() {
        if (role_ == 0U || cursor_ >= end_) return false;
        auto* reset = reinterpret_cast<__ubuf__ uint8_t*>(ub_->reset_pattern);
        if (role_ == 3U) {
            if (!bitmap_loaded_) {
                auto* length = math::advance_ptr<__gm__ uint8_t>(
                    mem_.get_count_recv_ptr(local_, source_), offsetof(layout::CountFrame, card_tokens));
                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID6);
                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID6);
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_->bitmap), length, 1U, 32U, 0U, 0U, false,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID6);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID6);
                const uint32_t old_bs = math::min(ub_->bitmap[1], L::kCapacity);
                end_ = kEp16CountFramesTotal + math::ceil_div(old_bs, kPlanTokens);
                bitmap_loaded_ = true;
            }
            const uint32_t stop = math::min(cursor_ + 8U, end_);
            for (; cursor_ < stop; ++cursor_) {
                auto* frame = cursor_ < L::kNumRanks
                                  ? reinterpret_cast<__gm__ uint8_t*>(mem_.get_count_recv_ptr(local_, cursor_))
                                  : (cursor_ < kEp16CountFramesTotal
                                         ? reinterpret_cast<__gm__ uint8_t*>(
                                               mem_.get_count_relay_ptr(local_, cursor_ - L::kNumRanks))
                                         : mem_.get_plan_ptr(local_, cursor_ - kEp16CountFramesTotal));
                asc_copy_ub2gm_align(frame, reset, 1U, 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
            }
            return cursor_ < end_;
        }
        if (!bitmap_loaded_) {
            auto* frame = mem_.get_count_recv_ptr(local_, source_);
            auto* src_ptr = math::advance_ptr<__gm__ uint8_t>(
                frame, role_ == 1U ? offsetof(layout::CountFrame, card_tokens)
                                   : offsetof(layout::CountFrame, card_bitmap));
            const uint32_t bytes = role_ == 1U ? 32U : 64U;
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID6);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID6);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_->bitmap), src_ptr, 1U, bytes, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID6);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID6);
            if (role_ == 1U) {
                end_ = math::min(end_, math::min(ub_->bitmap[1], L::kCapacity));
                cursor_ = math::min(cursor_, end_);
            }
            bitmap_loaded_ = true;
        }
        if (role_ == 1U) {
            const uint32_t stop = math::min(cursor_ + 8U, end_);
            for (; cursor_ < stop; ++cursor_) {
                reset_mirror_slot(mem_.get_mirror_buffer(local_).get_token_buffer(cursor_), reset);
            }
            return cursor_ < end_;
        }
        for (uint32_t issued = 0U; cursor_ < end_ && issued < 8U;) {
            const uint32_t bits = ub_->bitmap[cursor_ / 32U] >> (cursor_ % 32U);
            if (!bits) {
                cursor_ = math::min((cursor_ / 32U + 1U) * 32U, end_);
                continue;
            }
            cursor_ = math::min(cursor_ + uint32_t(__builtin_ctz(bits)), end_);
            if (cursor_ == end_) break;
            reset_recv_slot(mem_.get_recv_buffer(local_).get_token_buffer(source_, cursor_), reset);
            ++cursor_;
            ++issued;
        }
        return cursor_ < end_;
    }

    __aicore__ inline void finish() {
        while (step()) {}
    }
};

// Checks 32B probes: a 32B probe is considered unready iff ALL 8 uint32 words equal
// kEp16TokenSentinel (256-bit immunity against arbitrary FP8 payloads), or for SaveLengths
// checks word 0 on CountFrames (where counts[0] is never kEp16TokenSentinel once valid).
template <bool SaveLengths = false, bool CheckAll8Words = false>
__simd_vf__ inline void ep16_count_unready_probes_vf(__ubuf__ uint32_t* output, __ubuf__ uint32_t* probes,
                                                     uint32_t rows, uint32_t blocks, uint32_t stride_words,
                                                     uint16_t probe_shift = 3U, uint32_t active_rows = UINT32_MAX) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto active = asc_update_mask_b32(blocks);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index;
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(probe_shift), all);
    for (uint32_t row = 0U; row < rows; ++row) {
        if (!(active_rows & (1U << row))) continue;
        vector_uint32_t values = asc_gather(probes + row * stride_words, index, active);
        auto unready = asc_eq_scalar(values, kEp16TokenSentinel, active);
        if constexpr (CheckAll8Words) {
            for (uint32_t w = 1U; w < 8U; ++w) {
                vector_uint32_t wval = asc_gather(probes + row * stride_words + w, index, active);
                unready = asc_and(unready, asc_eq_scalar(wval, kEp16TokenSentinel, active), active);
            }
        }
        if constexpr (SaveLengths) {
            vector_uint32_t zero;
            asc_duplicate_scalar(zero, 0U, all);
            asc_shiftright_scalar(values, values, int16_t(kEp16CountTokenShift), active);
            asc_select(values, values, zero, active);
            asc_storealign(output + 8U, values, active);
        }
        vector_uint32_t matches, total;
        asc_duplicate_scalar(matches, 0U, all);
        asc_duplicate_scalar_merge(matches, 1U, unready);
        asc_reduce_sum(total, matches, all);
        asc_storealign(output + row * 8U, total, one);
    }
}

template <class L>
__aicore__ inline void ep16_read_routes(uint64_t address, __ubuf__ uint32_t* routes, uint32_t bs) {
    if (bs == 0U) return;
    if ((bs * L::kTopK) % 64U) {
        ep16_fill_words_vf(routes, UINT32_MAX,
                           static_cast<uint32_t>(math::align<uint64_t>(bs * L::kWeightBytes, 256U)) / 4U);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(routes), reinterpret_cast<__gm__ uint8_t*>(address), 1U,
                         bs * L::kWeightBytes, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         bs * L::kWeightBytes, static_cast<uint32_t>(math::align(bs * L::kWeightBytes, 32U)));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

template <class L, bool SaveLengths = false>
__aicore__ inline bool ep16_try_count_flags(__gm__ layout::CountFrame* slot, uint32_t count,
                                            __ubuf__ typename L::CountPollUB* scratch) {
    const uint32_t words = count * 8U;
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(scratch->flags),
                         reinterpret_cast<__gm__ uint8_t*>(slot), count, 32U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), 32U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ep16_count_unready_probes_vf<SaveLengths, false>(scratch->result, scratch->flags[0], 1U, count, words);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    return scratch->result[0] == 0U;
}

template <class L>
__simd_vf__ inline void ep16_prepare_count_frame_vf(__ubuf__ uint32_t* input, uint32_t bs, uint32_t target,
                                                    __ubuf__ layout::CountFrame* frame) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto all_half = asc_create_mask_b16(PAT_ALL);
    uint32_t packed_lanes = 64U, one_word = 1U;
    const auto packed_mask = asc_update_mask_b8(packed_lanes);
    const auto one_mask = asc_update_mask_b32(one_word);
    constexpr uint32_t batch_tokens = 64U >> layout::ceil_log2(L::kTopK);
    const uint32_t first_expert = target * L::kExpertsPerRank;
    vector_int32_t lanes = asc_arange(0);
    vector_uint16_t histogram, packed16;
    vector_uint8_t packed8;
    vector_uint32_t token, k, index, value, local, found, shifted, token_total, counts, reduced, zero, one, wrap,
        invalid, bitmap, weights, position, bit_mask;
    asc_mul_scalar(token, reinterpret_cast<vector_uint32_t&>(lanes), ((1U << 20U) + L::kTopK - 1U) / L::kTopK, all);
    asc_shiftright_scalar(token, token, int16_t(20), all);
    asc_mul_scalar(k, token, L::kTopK, all);
    asc_sub(k, reinterpret_cast<vector_uint32_t&>(lanes), k, all);
    asc_duplicate_scalar(histogram, uint16_t(0), all_half);
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_duplicate_scalar(invalid, 255U, all);
    asc_duplicate_scalar(bit_mask, 31U, all);
    token_total = bitmap = zero;
    for (uint32_t first = 0U; first < bs; first += batch_tokens) {
        uint32_t words = math::min(bs - first, batch_tokens) * L::kTopK;
        const auto active = asc_update_mask_b32(words);
        asc_loadalign(value, input + first * L::kTopK);
        const auto match = asc_lt_scalar(value, first_expert + L::kExpertsPerRank,
                                         asc_ge_scalar(value, first_expert, active));
        asc_add_scalar(local, value, 0U - first_expert, all);
        asc_select(local, local, invalid, match);
        asc_pack_to_low(packed16, local);
        asc_pack_to_low(packed8, packed16);
        asc_frequency_histogram_bin0(histogram, packed8, packed_mask);
        asc_select(found, one, zero, match);
        for (uint16_t step = 1U; step < L::kTopK; step <<= 1U) {
            asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lanes), 64U - step, all);
            asc_and(index, index, wrap, all);
            const auto within = asc_ge_scalar(k, uint32_t(step), all);
            asc_gather(shifted, found, index);
            asc_select(shifted, shifted, zero, within);
            asc_or(found, found, shifted, all);
        }
        const auto last = asc_eq_scalar(k, L::kTopK - 1U, active);
        asc_select(found, found, zero, last);
        asc_add(token_total, token_total, found, all);
        asc_add_scalar(position, token, first, all);
        asc_and(index, position, bit_mask, all);
        asc_shiftleft(weights, one, reinterpret_cast<vector_int32_t&>(index), all);
        for (uint16_t half = 0U; half < (batch_tokens + 31U) / 32U; ++half) {
            if (first + uint32_t(half) * 32U >= bs) continue;
            auto selected = last;
            if constexpr (batch_tokens > 32U)
                selected = asc_and(
                    selected,
                    asc_lt_scalar(token, uint32_t(half + 1U) * 32U, asc_ge_scalar(token, uint32_t(half) * 32U, all)),
                    all);
            asc_select(shifted, weights, zero, asc_ne_scalar(found, 0U, selected));
            asc_reduce_sum(reduced, shifted, all);
            asc_or(bitmap, bitmap, reduced, all);
            if (batch_tokens >= 32U || (first + batch_tokens) % 32U == 0U || first + batch_tokens >= bs) {
                asc_duplicate_scalar(index, (first + uint32_t(half) * 32U) / 32U, all);
                asc_scatter(frame->card_bitmap, bitmap, index, one_mask);
                bitmap = zero;
            }
        }
    }
    asc_unpack_lower(counts, histogram);
    uint32_t bitmap_words = 16U, tail_words = 48U;
    asc_storealign(frame->card_bitmap, zero,
                   asc_ge_scalar(lanes, int32_t((bs + 31U) / 32U), asc_update_mask_b32(bitmap_words)));
    asc_storealign(&frame->card_tokens, zero, asc_ge_scalar(lanes, int32_t(2), asc_update_mask_b32(tail_words)));
    asc_reduce_sum(reduced, token_total, all);
    asc_storealign(&frame->card_tokens, reduced, one_mask);
    asc_duplicate_scalar(reduced, bs, all);
    asc_duplicate_scalar(index, 1U, all);
    asc_scatter(&frame->card_tokens, reduced, index, one_mask);
    asc_select(counts, counts, zero, asc_lt_scalar(reinterpret_cast<vector_uint32_t&>(lanes), L::kExpertsPerRank, all));
    asc_duplicate_scalar(reduced, bs << kEp16CountTokenShift, all);
    asc_select(reduced, reduced, zero, one_mask);
    asc_or(counts, counts, reduced, all);
    asc_storealign(frame->counts, counts, all);
}

__simd_vf__ inline void ep16_count_expert_hits_vf(__ubuf__ uint32_t* input, uint32_t words, uint32_t first_expert,
                                                  uint32_t experts, __ubuf__ uint32_t* output) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto all_half = asc_create_mask_b16(PAT_ALL);
    uint32_t packed_lanes = 64U;
    const auto packed_mask = asc_update_mask_b8(packed_lanes);
    vector_uint16_t histogram, packed16;
    vector_uint8_t packed8;
    vector_uint32_t value, local, invalid, counts;
    asc_duplicate_scalar(histogram, uint16_t(0), all_half);
    asc_duplicate_scalar(invalid, 255U, all);
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U) {
        const auto active = asc_update_mask_b32(remaining);
        asc_loadalign(value, input + offset);
        const auto match =
            asc_lt_scalar(value, first_expert + experts, asc_ge_scalar(value, first_expert, active));
        asc_add_scalar(local, value, 0U - first_expert, all);
        asc_select(local, local, invalid, match);
        asc_pack_to_low(packed16, local);
        asc_pack_to_low(packed8, packed16);
        asc_frequency_histogram_bin0(histogram, packed8, packed_mask);
    }
    asc_unpack_lower(counts, histogram);
    asc_storealign(output, counts, asc_update_mask_b32(experts));
}

__simd_callee__ inline void ep16_prefix_sum_regs(vector_uint32_t& values) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, shifted, zero, wrap;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    for (uint16_t step = 1U; step < 64U; step <<= 1U) {
        asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), 64U - step, all);
        asc_and(index, index, wrap, all);
        asc_gather(shifted, values, index);
        asc_select(shifted, shifted, zero, asc_ge_scalar(lane, int32_t(step), all));
        asc_add(values, values, shifted, all);
    }
}

template <class L>
__simd_vf__ inline void Ep16PairMasksVF(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes, uint32_t count,
                                        uint32_t ownFirst) {
    const auto live = asc_update_mask_b32(count);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t source, dest, masks, bit;
    asc_mul_scalar(source, reinterpret_cast<vector_uint32_t&>(lane), L::kTopK, live);
    asc_shiftleft_scalar(dest, reinterpret_cast<vector_uint32_t&>(lane), int16_t(4), live);
    asc_duplicate_scalar(masks, 0U, live);
    for (uint16_t k = 0; k < L::kTopK; ++k) {
        auto id = asc_gather(routes + k, source, live);
        auto own = asc_and(asc_ge_scalar(id, ownFirst, live),
                           asc_lt_scalar(id, ownFirst + L::kNumExperts / 2U, live), live);
        asc_duplicate_scalar(bit, 0U, live);
        asc_duplicate_scalar_merge(bit, 1U << (8U + k), asc_lt_scalar(id, L::kNumExperts, live));
        asc_duplicate_scalar_merge(bit, 1U << k, own);
        asc_or(masks, masks, bit, live);
    }
    asc_scatter(out, masks, dest, live);
}

// Publishes own rank's Pair8 plan slice into local pair8_plan[0] and (rank^8).plan_inbox.
// Executed by the 16 URMA cores (`worker = 0..15`) right after URMA doorbell submission.
template <class L>
__aicore__ inline void Ep16PublishPairPlansFromSender(__gm__ uint8_t* expert_scales, __gm__ uint8_t* pair8_plan,
                                                      const uint64_t* peer_unbiased, uint32_t rank, uint32_t worker,
                                                      uint32_t bs, __ubuf__ typename L::SenderUB* ub,
                                                      const layout::EPWorkspaceLayout<L>& mem) {
    const uint32_t blocks = math::ceil_div(bs, kPlanTokens);
    const uint32_t first = blocks * worker / kSenderCount;
    const uint32_t end = blocks * (worker + 1U) / kSenderCount;
    if (first == end) return;
    const uint32_t own_first = (rank >> 3U) * (L::kNumExperts / 2U);
    auto* span = ub->work.phase.active.plans[0];
    auto* routes = ub->state.routes;
    ep16_fill_words_vf(reinterpret_cast<__ubuf__ uint32_t*>(span), 0U, (end - first) * 128U);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    for (uint32_t block = first; block < end; ++block) {
        const uint32_t token = block * kPlanTokens;
        const uint32_t count = math::min(kPlanTokens, bs - token);
        auto* frame = span + (block - first) * 512U;
        asc_copy_gm2ub_align(frame + 32U, expert_scales + uint64_t(token) * L::kWeightBytes, count, L::kWeightBytes,
                             0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kWeightBytes,
                             kPlanRecordBytes);
        Ep16PairMasksVF<L>(reinterpret_cast<__ubuf__ uint32_t*>(frame), routes + token * L::kTopK, count, own_first);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    auto* peer = reinterpret_cast<__gm__ uint8_t*>(peer_unbiased[ep16_rdma::PairedRank(rank)]);
    auto* wire = mem.get_plan_ptr(peer, first);
    asc_copy_ub2gm_align(wire + 32U, span + 32U, end - first, 480U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         512U, 512U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    asc_copy_ub2gm_align(wire, span, end - first, 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, 512U);
    constexpr uint32_t records_bytes = kPlanRecordBytes * kPlanTokens;
    const uint32_t full = math::min(end, bs / kPlanTokens) - first;
    auto* own = pair8_plan + first * records_bytes;
    if (full)
        asc_copy_ub2gm_align(own, span, full, records_bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             records_bytes, 512U);
    if (full != end - first) {
        const uint32_t tail = (bs % kPlanTokens) * kPlanRecordBytes;
        asc_copy_ub2gm_align(own + full * records_bytes, span + full * 512U, 1U, tail,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, tail, tail);
    }
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

// Collects paired rank's Pair8 plan slice into pair8_plan[1].
// Executed by the 16 RDMA cores (`worker = 0..15`) while RDMA writes are in flight.
template <class L>
__aicore__ inline void Ep16CollectPairPlansFromSender(__gm__ uint8_t* pair8_plan, uint64_t local_unbiased,
                                                      uint32_t rank, uint32_t worker, __ubuf__ typename L::SenderUB* ub,
                                                      const layout::EPWorkspaceLayout<L>& mem,
                                                      WorkspaceCleanup<L>& cleanup) {
    auto* base = reinterpret_cast<__gm__ uint8_t*>(local_unbiased);
    auto* source_count = mem.get_count_recv_ptr(base, ep16_rdma::PairedRank(rank));
    auto* scratch = &ub->work.phase.active.count_poll;
    while (!ep16_try_count_flags<L>(source_count, 1U, scratch)) cleanup.step();
    const uint32_t bs = scratch->flags[0][0] >> kEp16CountTokenShift;
    const uint32_t blocks = math::ceil_div(bs, kPlanTokens);
    const uint32_t first = blocks * worker / kRelayCount;
    const uint32_t end = blocks * (worker + 1U) / kRelayCount;
    if (first == end) return;
    constexpr uint32_t full_bytes = kPlanTokens * kPlanRecordBytes;
    const uint32_t full_blocks = math::min(end, bs / kPlanTokens) - first;
    const uint32_t first_token = first * kPlanTokens;
    const uint32_t bytes = (math::min(bs, end * kPlanTokens) - first_token) * kPlanRecordBytes;
    auto* incoming = mem.get_plan_ptr(base, first);
    while (!ep16_try_count_flags<L>(reinterpret_cast<__gm__ layout::CountFrame*>(incoming), end - first, scratch))
        cleanup.step();
    auto* packed = ub->work.phase.active.plans[0];
    if (full_blocks)
        asc_copy_gm2ub_align(packed, incoming, full_blocks, full_bytes, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, full_bytes);
    const uint32_t full_total = full_blocks * full_bytes;
    const uint32_t tail = bytes - full_total;
    if (tail)
        asc_copy_gm2ub_align(packed + full_total, mem.get_plan_ptr(base, first + full_blocks), 1U, tail, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, tail, tail);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(pair8_plan + (L::kCapacity + first_token) * kPlanRecordBytes, packed, 1U, bytes,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

// Atomic two-part CountFrame publication: body [32..512) + DSB_DDR + head [0..32)
// so observing counts[0] != sentinel guarantees card_bitmap and num_tokens are visible.
__aicore__ inline void ep16_store_count_frame(__gm__ layout::CountFrame* dst, __ubuf__ uint8_t* src) {
    auto* out = reinterpret_cast<__gm__ uint8_t*>(dst);
    asc_copy_ub2gm_align(out + 32U, src + 32U, 1U, sizeof(layout::CountFrame) - 32U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame) - 32U,
                         sizeof(layout::CountFrame) - 32U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    asc_copy_ub2gm_align(out, src, 1U, 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

template <class L>
__aicore__ inline void ep16_publish_counts(__gm__ uint8_t* expert_ids, const uint64_t* peer_unbiased, uint32_t rank,
                                           uint32_t target, const layout::EPWorkspaceLayout<L>& mem, uint32_t bs,
                                           __ubuf__ typename L::ReceiverUBLayout* ub) {
    auto* counts = &ub->staging.counts;
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&counts->frame);
    ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), counts->routes, bs);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    ep16_prepare_count_frame_vf<L>(counts->routes, bs, target, &counts->frame);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const bool cross = !ep16_rdma::SameZone(rank, target);
    auto* output = cross ? mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(
                                                       peer_unbiased[ep16_rdma::PairedRank(rank)]),
                                                   target & 7U)
                         : mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_unbiased[target]), rank);
    ep16_store_count_frame(output, frame);
}

template <class L>
__aicore__ inline void ep16_forward_counts(const uint64_t* peer_unbiased, uint64_t local_unbiased, uint32_t rank,
                                           uint32_t relay_idx, const layout::EPWorkspaceLayout<L>& mem,
                                           __ubuf__ typename L::ReceiverUBLayout* ub, WorkspaceCleanup<L>& cleanup) {
    const uint32_t paired = ep16_rdma::PairedRank(rank);
    const uint32_t target = (rank & 8U) | relay_idx;
    auto* incoming = mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(local_unbiased), relay_idx);
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&ub->staging.counts.frame);
    while (!ep16_try_count_flags<L>(incoming, 1U, &ub->control.count)) cleanup.step();
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(frame, reinterpret_cast<__gm__ uint8_t*>(incoming), 1U, sizeof(layout::CountFrame), 0U, 0U,
                         false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame),
                         sizeof(layout::CountFrame));
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    auto* output = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_unbiased[target]), paired);
    ep16_store_count_frame(output, frame);
}

__simd_vf__ inline void ep16_compute_products_vf(__ubuf__ float* maximum, __ubuf__ float* products,
                                                 __ubuf__ bfloat16_t* token, __ubuf__ float* smooth, uint32_t count) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float total;
    asc_duplicate_scalar(total, 0.0f, all);
    for (uint32_t offset = 0U; offset < count; offset += 64U) {
        uint32_t remaining = count - offset;
        const auto active = asc_update_mask_b32(remaining);
        vector_bfloat16_t source;
        vector_float input, coeff, product, absolute;
        asc_loadalign_unpack(source, token + offset);
        asc_bfloat162float(input, source, active, ASC_POSITION_EVEN);
        asc_loadalign(coeff, smooth + offset);
        asc_mul(product, input, coeff, active);
        asc_storealign(products + offset, product, active);
        asc_duplicate_scalar(absolute, 0.0f, all);
        asc_abs(absolute, product, active);
        asc_max(total, total, absolute, all);
    }
    vector_float reduced;
    asc_reduce_max(reduced, total, all);
    uint32_t one = 1U;
    asc_storealign(maximum, reduced, asc_update_mask_b32(one));
}

__simd_vf__ inline void ep16_quantize_products_vf(__ubuf__ int8_t* output, __ubuf__ float* products, float alpha,
                                                  uint32_t count) {
    const auto halves = asc_create_mask_b16(PAT_ALL);
    for (uint32_t offset = 0U; offset < count; offset += 64U) {
        uint32_t remaining = count - offset;
        const auto active = asc_update_mask_b32(remaining);
        uint32_t lanes = count - offset < 64U ? count - offset : 64U;
        const auto packed = asc_update_mask_b16(lanes);
        vector_float values;
        vector_int32_t rounded;
        vector_half fp16;
        vector_int8_t int8;
        vector_uint16_t packed_values;
        asc_loadalign(values, products + offset);
        asc_mul_scalar(values, values, alpha, active);
        asc_float2int32_rn_sat(rounded, values, active);
        asc_int322float_rn(values, rounded, active);
        asc_mul_scalar(values, values, 1.0f / 131072.0f, active);
        asc_mul_scalar(values, values, 1.0f, active);
        asc_mul_scalar(values, values, 131072.0f, active);
        asc_float2half_rn(fp16, values, active, ASC_POSITION_EVEN);
        asc_half2int8_rz_sat(int8, fp16, halves, ASC_POSITION_EVEN);
        asc_pack_to_low(packed_values, reinterpret_cast<vector_uint32_t&>(int8));
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(output + offset), packed_values, packed);
    }
}

__aicore__ inline void ep16_read_local_field(__gm__ uint8_t* input, __ubuf__ uint8_t* output, uint32_t bytes) {
    const uint32_t padded_bytes = static_cast<uint32_t>(math::align<uint64_t>(bytes, 32U));
    const uint8_t padding = static_cast<uint8_t>(padded_bytes - bytes);
    asc_copy_gm2ub_align(output, input, 1U, bytes, 0U, padding, padding != 0U,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, padded_bytes);
}

template <class L>
__aicore__ inline void ep16_compute_rdma_selection(__ubuf__ uint32_t* routes, __ubuf__ uint32_t* selected,
                                                   uint32_t rank, uint32_t bs, uint32_t rdma_percent) {
    uint32_t candidate_idx = 0U;
    for (uint32_t t = 0U; t < bs; ++t) {
        bool has_cross = false;
        if (rdma_percent > 0U) {
            for (uint32_t k = 0U; k < L::kTopK; ++k) {
                const uint32_t expert = routes[t * L::kTopK + k];
                if (expert < L::kNumExperts && !ep16_rdma::SameZone(rank, expert / L::kExpertsPerRank)) {
                    has_cross = true;
                    break;
                }
            }
        }
        if (has_cross) {
            selected[t] = ep16_rdma::SelectCandidate(candidate_idx, rdma_percent) ? 1U : 0U;
            ++candidate_idx;
        } else {
            selected[t] = 0U;
        }
    }
}

// Phase A (all 32 sender cores): cooperatively stage/quantize [0, bs) payloads into
// registered SHMEM GM (`mem.staged_payload`), generate 96B URMA & RDMA controls,
// and synchronize within each 8-core token group via `mem.stage_done[g][0..7]`.
template <class L>
__aicore__ inline void ep16_stage_group_inputs(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids,
                                               __gm__ uint8_t* input_scales, __gm__ uint8_t* local_unbiased,
                                               uint32_t rank, uint32_t core, uint32_t bs, uint32_t wire_epoch,
                                               uint32_t rdma_percent, const layout::EPWorkspaceLayout<L>& mem,
                                               __ubuf__ typename L::SenderUB* ub, WorkspaceCleanup<L>& cleanup) {
    using Wire = typename L::Wire;
    const uint32_t g = Ep16SenderGroup(core);
    const uint32_t lane = Ep16SenderLane(core);
    const uint32_t g_first = bs * g / kEp16SenderGroups;
    const uint32_t g_end = bs * (g + 1U) / kEp16SenderGroups;
    const uint32_t g_count = g_end - g_first;
    const uint32_t s_first = g_first + g_count * lane / kEp16SendersPerGroup;
    const uint32_t s_end = g_first + g_count * (lane + 1U) / kEp16SendersPerGroup;
    const uint32_t s_count = s_end - s_first;

    ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), ub->state.routes, bs);
    ep16_compute_rdma_selection<L>(ub->state.routes, ub->state.selected, rank, bs, rdma_percent);

    if (s_count > 0U) {
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        for (uint32_t first_expert = 0U; first_expert < L::kNumExperts; first_expert += 64U)
            ep16_count_expert_hits_vf(ub->state.routes, s_first * L::kTopK, first_expert,
                                      math::min(L::kNumExperts - first_expert, 64U), ub->state.seen + first_expert);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

        if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->work.phase.stage.smooth), input_scales, 1U,
                                 L::kHiddenElems * 4U, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 L::kHiddenElems * 4U, static_cast<uint32_t>(math::align(L::kHiddenElems * 4U, 32U)));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            // Prefetch first BF16 token.
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->work.phase.stage.input[s_first & 1U]),
                                 x + uint64_t(s_first) * L::kHiddenElems * 2U, 1U, L::kHiddenElems * 2U, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kHiddenElems * 2U,
                                 static_cast<uint32_t>(math::align(L::kHiddenElems * 2U, 32U)));
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(s_first & 1U));
        }

        uint32_t pending_slots = 0U;
        for (uint32_t token = s_first; token < s_end; ++token) {
            if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
                if (token + 1U < s_end) {
                    const uint32_t next_lane = (token + 1U) & 1U;
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->work.phase.stage.input[next_lane]),
                                         x + uint64_t(token + 1U) * L::kHiddenElems * 2U, 1U, L::kHiddenElems * 2U, 0U,
                                         0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kHiddenElems * 2U,
                                         static_cast<uint32_t>(math::align(L::kHiddenElems * 2U, 32U)));
                    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(next_lane));
                }
            }
            cleanup.step();
            const uint32_t slot = (token - s_first) & 1U;
            if (pending_slots & (1U << slot)) {
                asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
                pending_slots &= ~(1U << slot);
            }
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
            auto* payload_ub = ub->work.phase.stage.payload[slot];
            if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
                const uint32_t in_lane = token & 1U;
                asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(in_lane));
                ep16_compute_products_vf(ub->work.phase.stage.scalar, ub->work.phase.stage.products,
                                         reinterpret_cast<__ubuf__ bfloat16_t*>(ub->work.phase.stage.input[in_lane]),
                                         ub->work.phase.stage.smooth, L::kHiddenElems);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                const float maximum = ub->work.phase.stage.scalar[0];
                const float alpha = maximum == 0.0f ? 0.0f : 127.0f / maximum;
                const float dequant = maximum == 0.0f ? 0.0f : 1.0f / alpha;
                asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
                if (maximum == 0.0f)
                    ep16_fill_words_vf(reinterpret_cast<__ubuf__ uint32_t*>(payload_ub), 0U, L::kHiddenElems / 4U);
                else
                    ep16_quantize_products_vf(reinterpret_cast<__ubuf__ int8_t*>(payload_ub),
                                              ub->work.phase.stage.products, alpha, L::kHiddenElems);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                auto* sf = reinterpret_cast<__ubuf__ uint32_t*>(payload_ub + L::kHiddenBytes);
                for (uint32_t w = 0U; w < L::kAlignedScaleBytes / 4U; ++w) sf[w] = 0U;
                *reinterpret_cast<__ubuf__ float*>(payload_ub + L::kHiddenBytes) = dequant;
                asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            } else {
                ep16_read_local_field(x + uint64_t(token) * L::kHiddenBytes, payload_ub, L::kHiddenBytes);
                if constexpr (L::kScaleBytes > 0U) {
                    ep16_read_local_field(input_scales + uint64_t(token) * L::kScaleBytes, payload_ub + L::kHiddenBytes,
                                          L::kScaleBytes);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            }
            // NOTALLOC_CLEAN ensures NIC DMA (URMA/RDMA) observes staged payload directly in HBM.
            asc_copy_ub2gm_align(mem.get_staged_payload_ptr(local_unbiased, token), payload_ub, 1U, L::kPayloadBytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, L::kPayloadBytes, L::kPayloadBytes);

            // Build 96B RoutingControl for URMA (and RDMA if token is RDMA-selected),
            // ping-ponged by `slot` so PIPE_S never overwrites an in-flight MTE3 control copy.
            uint32_t destinations = 0U, duplicate_cards = 0U, cross_targets = 0U;
            auto& uctrl = ub->state.ctrl_out[slot][0];
            for (uint32_t k = 0U; k < 8U; ++k) {
                uctrl.expert_id[k] = Wire::kInvalidExpertId;
                uctrl.expert_ordinal[k] = Wire::kInvalidExpertOrdinal;
            }
            for (uint32_t k = 0U; k < L::kTopK; ++k) {
                const uint32_t expert = ub->state.routes[token * L::kTopK + k];
                if (expert >= L::kNumExperts) continue;
                uctrl.expert_id[k] = uint16_t(expert);
                uctrl.expert_ordinal[k] = uint16_t(ub->state.seen[expert]++);
                const uint32_t dest = expert / L::kExpertsPerRank;
                const uint32_t bit = 1U << dest;
                if (destinations & bit) {
                    duplicate_cards |= bit;
                    continue;
                }
                destinations |= bit;
                if (!ep16_rdma::SameZone(rank, dest)) cross_targets |= bit;
            }
            const bool is_rdma = ub->state.selected[token] != 0U;
            uctrl.global_id = rank * L::kCapacity + token;
            uctrl.duplicate_cards = duplicate_cards;
            uctrl.relay_targets = is_rdma ? 0U : cross_targets;
            for (uint32_t i = 0U; i < 5U; ++i) uctrl.reserved[i] = 0U;
            for (uint32_t i = 0U; i < 8U; ++i) uctrl.trailer[i] = token;
            if (is_rdma) {
                auto& rctrl = ub->state.ctrl_out[slot][1];
                for (uint32_t k = 0U; k < 8U; ++k) {
                    rctrl.expert_id[k] = uctrl.expert_id[k];
                    rctrl.expert_ordinal[k] = uctrl.expert_ordinal[k];
                }
                rctrl.global_id = uctrl.global_id;
                rctrl.duplicate_cards = duplicate_cards;
                rctrl.relay_targets = 0U;
                for (uint32_t i = 0U; i < 5U; ++i) rctrl.reserved[i] = 0U;
                for (uint32_t i = 0U; i < 8U; ++i) rctrl.trailer[i] = wire_epoch;
            }
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(mem.get_urma_control_ptr(local_unbiased, token)),
                                 reinterpret_cast<__ubuf__ uint8_t*>(&uctrl), 1U, layout::kControlBytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, layout::kControlBytes, layout::kControlBytes);
            if (is_rdma) {
                asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(mem.get_rdma_control_ptr(local_unbiased, token)),
                                     reinterpret_cast<__ubuf__ uint8_t*>(&ub->state.ctrl_out[slot][1]), 1U,
                                     layout::kControlBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                     layout::kControlBytes, layout::kControlBytes);
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
            pending_slots |= 1U << slot;
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot)
            if (pending_slots & (1U << slot)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
    }

    // Drain staged writes to HBM and publish this core's stage_done flag.
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    for (uint32_t w = 0U; w < 8U; ++w) ub->state.stage_flags[lane][w] = wire_epoch;
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(mem.get_stage_done_ptr(local_unbiased, g, lane)),
                         reinterpret_cast<__ubuf__ uint8_t*>(ub->state.stage_flags[lane]), 1U, layout::kStageFlagBytes,
                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, layout::kStageFlagBytes, layout::kStageFlagBytes);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);

    // Wait for all 8 sender cores in group `g` to finish staging before URMA/RDMA submission.
    for (;;) {
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->state.stage_flags),
                             reinterpret_cast<__gm__ uint8_t*>(mem.get_stage_done_ptr(local_unbiased, g, 0U)), 1U,
                             kEp16SendersPerGroup * layout::kStageFlagBytes, 0U, 0U, false,
                             asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                             kEp16SendersPerGroup * layout::kStageFlagBytes,
                             kEp16SendersPerGroup * layout::kStageFlagBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        bool all_done = true;
        for (uint32_t i = 0U; i < kEp16SendersPerGroup; ++i) {
            if (ub->state.stage_flags[i][0] != wire_epoch) {
                all_done = false;
                break;
            }
        }
        if (all_done) break;
        cleanup.step();
    }
}

// Phase B (16 URMA cores): submit 2 URMA queues (slot 7 mirror+bitmap first on lane 3),
// publish Pair8 plans, run bitmap-driven 8-slot MEM 2nd-hop mirror fanout, and reclaim CQs.
template <class L>
__aicore__ inline void ep16_urma_send_and_relay(__gm__ uint8_t* expert_scales, __gm__ uint8_t* pair8_plan_out,
                                                const uint64_t* peer_unbiased, uint32_t rank, uint32_t core,
                                                uint32_t bs, uint32_t wire_epoch,
                                                const layout::EPWorkspaceLayout<L>& mem,
                                                __ubuf__ typename L::SenderUB* ub, WorkspaceCleanup<L>& cleanup) {
    const uint32_t g = Ep16SenderGroup(core);
    const uint32_t lane = Ep16SenderLane(core);  // 0..3
    const uint32_t urma_idx = Ep16UrmaWorkerIndex(core);
    const uint32_t g_first = bs * g / kEp16SenderGroups;
    const uint32_t g_end = bs * (g + 1U) / kEp16SenderGroups;
    const uint32_t g_count = g_end - g_first;
    auto* local = reinterpret_cast<__gm__ uint8_t*>(peer_unbiased[rank]);

    const uint32_t slot_first = (lane == 3U) ? 7U : (2U * lane);
    const uint32_t slot_second = (lane == 3U) ? 6U : (2U * lane + 1U);
    const uint32_t slots[2] = {slot_first, slot_second};
    udma_sgl::QueueHandle queues[2]{};
    auto* task_tokens = ub->work.phase.active.relay_tasks;

    for (uint32_t q_i = 0U; q_i < 2U; ++q_i) {
        const uint32_t slot = slots[q_i];
        const uint32_t peer = ep16_rdma::UrmaPeer(rank, slot);
        const uint32_t qp = ep16_rdma::UrmaQpIndex(g, slot);
        uint32_t count = 0U;
        if (slot == 7U) {
            auto& bmp = ub->state.bitmap_out;
            for (uint32_t w = 0U; w < 4U; ++w) bmp.bits[w] = 0U;
            bmp.token_first = g_first;
            bmp.token_count = g_count;
            bmp.reserved[0] = 0U;
            bmp.reserved[1] = 0U;
            for (uint32_t w = 0U; w < 8U; ++w) bmp.epoch[w] = wire_epoch;
            for (uint32_t t = g_first; t < g_end; ++t) {
                if (ub->state.selected[t]) continue;
                bool has_cross = false;
                for (uint32_t k = 0U; k < L::kTopK; ++k) {
                    const uint32_t expert = ub->state.routes[t * L::kTopK + k];
                    if (expert < L::kNumExperts && !ep16_rdma::SameZone(rank, expert / L::kExpertsPerRank)) {
                        has_cross = true;
                        break;
                    }
                }
                if (!has_cross) continue;
                const uint32_t rel = t - g_first;
                bmp.bits[rel >> 5U] |= (1U << (rel & 31U));
                task_tokens[count++] = t;
            }
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(mem.get_bitmap_src_ptr(local, g)),
                                 reinterpret_cast<__ubuf__ uint8_t*>(&bmp), 1U, layout::kBitmapFrameBytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, layout::kBitmapFrameBytes,
                                 layout::kBitmapFrameBytes);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            queues[q_i] = udma_sgl::bind_queue(peer, qp, peer_unbiased[rank]);
            udma_sgl::submit_2sge_batch(queues[q_i], task_tokens, count, mem.mirror + L::kUrmaOffset, L::kTokenGmStride,
                                        mem.staged_payload, L::kPayloadBytes, L::kPayloadBytes, mem.urma_controls,
                                        layout::kControlBytes, layout::kControlBytes, true,
                                        mem.get_bitmap_recv_offset(g), mem.get_bitmap_src_offset(g),
                                        layout::kBitmapFrameBytes, ub->work.phase.active.wqe_buf, 65U, 3U);
        } else {
            for (uint32_t t = g_first; t < g_end; ++t) {
                bool hits_peer = false;
                for (uint32_t k = 0U; k < L::kTopK; ++k) {
                    const uint32_t expert = ub->state.routes[t * L::kTopK + k];
                    if (expert < L::kNumExperts && (expert / L::kExpertsPerRank) == peer) {
                        hits_peer = true;
                        break;
                    }
                }
                if (!hits_peer) continue;
                task_tokens[count++] = t;
            }
            if (count > 0U) {
                queues[q_i] = udma_sgl::bind_queue(peer, qp, peer_unbiased[rank]);
                udma_sgl::submit_2sge_batch(queues[q_i], task_tokens, count,
                                            mem.get_recv_slot_offset(rank, 0U) + L::kUrmaOffset, L::kTokenGmStride,
                                            mem.staged_payload, L::kPayloadBytes, L::kPayloadBytes, mem.urma_controls,
                                            layout::kControlBytes, layout::kControlBytes, false, 0U, 0U, 0U,
                                            ub->work.phase.active.wqe_buf, 65U, 3U);
            }
        }
    }

    // Overlap Pair8 plan publication with first-hop URMA network transit.
    Ep16PublishPairPlansFromSender<L>(expert_scales, pair8_plan_out, peer_unbiased, rank, urma_idx, bs, ub, mem);

    // Wait for paired rank's group bitmap frame (`wire_epoch` on all 8 trailer words).
    for (;;) {
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(&ub->state.bitmap_in),
                             reinterpret_cast<__gm__ uint8_t*>(mem.get_bitmap_recv_ptr(local, g)), 1U,
                             layout::kBitmapFrameBytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                             layout::kBitmapFrameBytes, layout::kBitmapFrameBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        bool ready = true;
        for (uint32_t w = 0U; w < 8U; ++w) {
            if (ub->state.bitmap_in.epoch[w] != wire_epoch) {
                ready = false;
                break;
            }
        }
        if (ready) break;
        cleanup.step();
    }

    // Compact mirror tokens assigned to this URMA core (`bit_ordinal % 4 == lane`).
    uint32_t num_relay = 0U, ordinal = 0U;
    const uint32_t peer_g_first = ub->state.bitmap_in.token_first;
    const uint32_t peer_g_count = math::min(ub->state.bitmap_in.token_count, 128U);
    for (uint32_t w = 0U; w < 4U; ++w) {
        uint32_t bits = ub->state.bitmap_in.bits[w];
        while (bits) {
            const uint32_t b = uint32_t(__builtin_ctz(bits));
            bits &= bits - 1U;
            const uint32_t rel = w * 32U + b;
            if (rel >= peer_g_count) break;
            if ((ordinal++ & 3U) == lane) {
                ub->work.phase.active.relay_tasks[num_relay++] = peer_g_first + rel;
            }
        }
    }

    // 8-slot (2 banks x 4 slots) MEM 2nd-hop mirror fanout pipeline.
    if (num_relay > 0U) {
        constexpr uint32_t kTile = kRelaySlots / 2U;
        const uint32_t paired_src = ep16_rdma::PairedRank(rank);
        const auto mirror = mem.get_mirror_buffer(local);
        uint32_t next_bank = 0U, active_banks = 0U;
        while (num_relay > 0U) {
            uint32_t deferred = 0U;
            for (uint32_t first = 0U; first < num_relay; first += kTile) {
                cleanup.step();
                const uint32_t sampled = math::min(num_relay - first, kTile);
                const uint32_t b_idx = next_bank & 1U;
                const uint32_t base = b_idx * kTile;
                const auto ev = static_cast<event_t>(b_idx);
                if (active_banks & (1U << b_idx)) {
                    asc_sync_wait(PIPE_MTE3, PIPE_S, ev);
                    active_banks &= ~(1U << b_idx);
                }
                uint32_t tokens[kTile];
                for (uint32_t i = 0U; i < sampled; ++i) tokens[i] = ub->work.phase.active.relay_tasks[first + i];
                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID7);
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
                // Phase 1: poll only the 512B-strided 32B arrival probes (bypassing L2).
                for (uint32_t i = 0U; i < sampled; ++i) {
                    asc_copy_gm2ub_align(ub->work.phase.active.tokens[base + i],
                                         mirror.get_token_buffer(tokens[i]).template get_probe_ptr<__gm__ uint8_t>(0U),
                                         L::kTokenProbeCount, 32U, 0U, 0U, false,
                                         asc_load_l2_cache_mode::NOTALLOC_CLEAN, 512U, 32U);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
                ep16_count_unready_probes_vf<false, true>(
                    ub->work.phase.active.probe_results[0],
                    reinterpret_cast<__ubuf__ uint32_t*>(ub->work.phase.active.tokens[base]), sampled,
                    L::kTokenProbeCount, L::kTokenUbStride / 4U, 3U);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                uint32_t ready_tokens[kTile];
                uint32_t ready_count = 0U;
                for (uint32_t i = 0U; i < sampled; ++i) {
                    if (ub->work.phase.active.probe_results[i][0] != 0U) {
                        ub->work.phase.active.relay_tasks[deferred++] = tokens[i];
                    } else {
                        ready_tokens[ready_count++] = tokens[i];
                    }
                }
                if (!ready_count) continue;
                // Phase 2: load full wire payload ONLY after all probes are verified ready in HBM.
                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID7);
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
                for (uint32_t r = 0U; r < ready_count; ++r) {
                    asc_copy_gm2ub_align(
                        ub->work.phase.active.tokens[base + r] + L::kUrmaOffset,
                        mirror.get_token_buffer(ready_tokens[r]).template get_urma_ptr<__gm__ uint8_t>(), 1U,
                        L::kTokenWireBytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                        L::kTokenWireBytes, L::kTokenWireBytes);
                }
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID7);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID7);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
                bool issued_any = false;
                for (uint32_t r = 0U; r < ready_count; ++r) {
                    auto* ctrl = reinterpret_cast<__ubuf__ layout::RoutingControl*>(
                        ub->work.phase.active.tokens[base + r] + L::kUrmaOffset + L::kPayloadBytes);
                    uint32_t targets = ctrl->relay_targets;
                    if (!targets) continue;
                    issued_any = true;
                    while (targets) {
                        const uint32_t target = uint32_t(__builtin_ctz(targets));
                        targets &= targets - 1U;
                        auto* dst_gm = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_unbiased[target]))
                                           .get_token_buffer(paired_src, ready_tokens[r])
                                           .template get_urma_ptr<__gm__ uint8_t>();
                        asc_copy_ub2gm_align(dst_gm, ub->work.phase.active.tokens[base + r] + L::kUrmaOffset, 1U,
                                             L::kTokenWireBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                             L::kTokenWireBytes, L::kTokenWireBytes);
                    }
                }
                if (issued_any) {
                    asc_sync_notify(PIPE_MTE3, PIPE_S, ev);
                    active_banks |= 1U << b_idx;
                    ++next_bank;
                }
            }
            num_relay = deferred;
        }
        for (uint32_t b_idx = 0U; b_idx < 2U; ++b_idx)
            if (active_banks & (1U << b_idx)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(b_idx));
    }

    // Reclaim own URMA CQs in submission order (monotonic on shared state_addr).
    udma_sgl::quiet(queues[0]);
    udma_sgl::quiet(queues[1]);
}

// Phase B (16 RDMA cores): submit 2 cross-zone RDMA queues (2-SGE HNS-1825 WRITE to +0B),
// overlap Pair8 plan collection with RDMA DMA, and reclaim own RDMA CQs.
template <class L>
__aicore__ inline void ep16_rdma_send_and_collect(__gm__ uint8_t* pair8_plan_out, uint64_t local_unbiased,
                                                  __gm__ uint8_t* rdma_stage_base, uint32_t rank, uint32_t core,
                                                  uint32_t bs, uint32_t rdma_percent, uint32_t gid_index,
                                                  uint32_t max_send_sge, const layout::EPWorkspaceLayout<L>& mem,
                                                  __ubuf__ typename L::SenderUB* ub, WorkspaceCleanup<L>& cleanup) {
    const uint32_t g = Ep16SenderGroup(core);
    const uint32_t rdma_lane = Ep16SenderLane(core) - kEp16UrmaPerGroup;  // 0..3
    const uint32_t rdma_idx = Ep16RdmaWorkerIndex(core);
    const uint32_t g_first = bs * g / kEp16SenderGroups;
    const uint32_t g_end = bs * (g + 1U) / kEp16SenderGroups;
    const uint32_t qp = ep16_rdma::RdmaQpIndex(g);

    rdma::QueueContext ctxs[2]{};
    if (rdma_stage_base != nullptr && rdma_percent > 0U && g_first < g_end) {
        auto* task_tokens = ub->work.phase.active.relay_tasks;
        auto* local_ptr = reinterpret_cast<__gm__ uint8_t*>(local_unbiased);
        for (uint32_t p_i = 0U; p_i < 2U; ++p_i) {
            const uint32_t cross_lane = 2U * rdma_lane + p_i;
            const uint32_t peer = ep16_rdma::RdmaPeer(rank, cross_lane);
            uint32_t count = 0U;
            for (uint32_t t = g_first; t < g_end; ++t) {
                if (!ub->state.selected[t]) continue;
                bool hits_peer = false;
                for (uint32_t k = 0U; k < L::kTopK; ++k) {
                    const uint32_t expert = ub->state.routes[t * L::kTopK + k];
                    if (expert < L::kNumExperts && (expert / L::kExpertsPerRank) == peer) {
                        hits_peer = true;
                        break;
                    }
                }
                if (!hits_peer) continue;
                task_tokens[count++] = t;
            }
            if (count == 0U) continue;
            const uint32_t q_idx = ep16_rdma::QueueIndex(g, cross_lane);
            const uint64_t state_addr =
                reinterpret_cast<uint64_t>(rdma_stage_base) + ep16_rdma::QueueStateOffset(q_idx);
            const uint64_t pending_addr =
                reinterpret_cast<uint64_t>(rdma_stage_base) + ep16_rdma::QueuePendingOffset(q_idx);
            const auto bind_status =
                rdma::bind_queue(ctxs[p_i], peer, qp, local_ptr, kEp16DispatchBytes, local_ptr, kEp16DispatchBytes,
                                 state_addr, pending_addr, gid_index, ep16_rdma::kPendingCapacity, max_send_sge);
            EP_DEVICE_ASSERT(bind_status == rdma::Status::success);
            const auto post_status =
                rdma::post_batch_2sge(ctxs[p_i], task_tokens, count,
                                      mem.get_recv_slot_offset(rank, 0U) + L::kRdmaOffset, L::kTokenGmStride,
                                      mem.staged_payload, L::kPayloadBytes, L::kPayloadBytes, mem.rdma_controls,
                                      layout::kControlBytes, layout::kControlBytes, ub->work.phase.active.wqe_buf,
                                      ub->work.phase.active.rdma_ctrl, 32U);
            EP_DEVICE_ASSERT(post_status == rdma::Status::success);
        }
    }

    // Overlap Pair8 paired-plan collection with RDMA NIC DMA.
    Ep16CollectPairPlansFromSender<L>(pair8_plan_out, local_unbiased, rank, rdma_idx, ub, mem, cleanup);

    // Reclaim own RDMA CQs.
    EP_DEVICE_ASSERT(rdma::quiet_raw(ctxs[0], ub->work.phase.active.wqe_buf, ub->work.phase.active.rdma_ctrl) ==
                     rdma::Status::success);
    EP_DEVICE_ASSERT(rdma::quiet_raw(ctxs[1], ub->work.phase.active.wqe_buf, ub->work.phase.active.rdma_ctrl) ==
                     rdma::Status::success);
}

template <class L>
__simd_vf__ inline void ep16_build_expert_prefixes_vf(__ubuf__ uint32_t* input, __ubuf__ uint32_t* output) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0), shift_index, zero_index;
    vector_uint32_t position, source, expert, index, count, scan, shifted, sum, broadcast, carry, wrap, zero,
        source_bits, count_mask;
    asc_duplicate_scalar(carry, 0U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(zero_index, 0, all);
    asc_duplicate_scalar(source_bits, 15U, all);
    asc_duplicate_scalar(count_mask, kEp16CountValueMask, all);
    for (uint16_t batch = 0U; batch < (L::kNumExperts + 63U) / 64U; ++batch) {
        asc_add_scalar(position, reinterpret_cast<vector_uint32_t&>(lane), batch * 64U, all);
        asc_and(source, position, source_bits, all);
        asc_shiftright_scalar(expert, position, int16_t(4), all);
        asc_shiftleft_scalar(index, source, int16_t(7), all);
        asc_add(index, index, expert, all);
        asc_add_scalar(index, index, offsetof(layout::CountFrame, counts) / 4U, all);
        const auto active = asc_lt_scalar(position, L::kNumExperts, all);
        count = asc_gather(input, index, all);
        asc_and(count, count, count_mask, all);
        asc_select(count, count, zero, active);
        scan = count;
        for (uint32_t step = 1U; step < 64U; step <<= 1U) {
            asc_add_scalar(shift_index, lane, int32_t(64U - step), all);
            asc_and(shift_index, shift_index, reinterpret_cast<vector_int32_t&>(wrap), all);
            asc_gather(shifted, scan, reinterpret_cast<vector_uint32_t&>(shift_index));
            const auto shifted_active = asc_ge_scalar(lane, int32_t(step), all);
            asc_select(shifted, shifted, zero, shifted_active);
            asc_add(scan, scan, shifted, all);
        }
        asc_add(scan, scan, carry, all);
        asc_storealign(output + batch * 64U, scan, all);
        asc_reduce_sum(sum, count, all);
        asc_gather(broadcast, sum, reinterpret_cast<vector_uint32_t&>(zero_index));
        asc_add(carry, carry, broadcast, all);
    }
}

template <class L>
__simd_vf__ inline void ep16_build_source_prefix_vf(__ubuf__ uint32_t* frames, __ubuf__ uint32_t* output) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t ranks = L::kNumRanks;
    const auto active = asc_update_mask_b32(ranks);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, values, zero;
    asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), sizeof(layout::CountFrame) / 4U, all);
    asc_add_scalar(index, index, offsetof(layout::CountFrame, card_tokens) / 4U, all);
    values = asc_gather(frames, index, active);
    asc_duplicate_scalar(zero, 0U, all);
    asc_select(values, values, zero, active);
    ep16_prefix_sum_regs(values);
    asc_storealign(output, values, all);
}

template <class L>
__simd_vf__ inline void ep16_source_bases_vf(__ubuf__ uint32_t* frames, __ubuf__ uint32_t* output, uint32_t source) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, totals, prior, values, zero, base, wrap, count_mask;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(count_mask, kEp16CountValueMask, all);
    totals = prior = zero;
    for (uint16_t s = 0U; s < L::kNumRanks; ++s) {
        if (s == source) prior = totals;
        asc_loadalign(values, frames + s * (sizeof(layout::CountFrame) / sizeof(uint32_t)) +
                                  offsetof(layout::CountFrame, counts) / sizeof(uint32_t));
        asc_and(values, values, count_mask, all);
        asc_add(totals, totals, values, all);
    }
    ep16_prefix_sum_regs(totals);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), 63U, all);
    asc_and(index, index, wrap, all);
    asc_gather(base, totals, index);
    asc_select(base, base, zero, asc_ge_scalar(lane, 1, all));
    asc_add(base, base, prior, all);
    uint32_t experts = L::kExpertsPerRank;
    const auto active = asc_update_mask_b32(experts);
    asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), L::kNumRanks, all);
    asc_add_scalar(index, index, source - 1U, all);
    const auto selected = asc_ne_scalar(index, UINT32_MAX, active);
    asc_select(index, index, zero, selected);
    asc_scatter(output, base, index, selected);
}

template <class L>
__simd_vf__ inline void ep16_build_pending_slots_vf(__ubuf__ uint32_t* bitmap, __ubuf__ uint32_t* output, uint32_t bs,
                                                    uint32_t source, uint32_t begin, uint32_t end,
                                                    uint32_t output_first) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t token, index, shift, bits, hit, scan, carry, last, zero, one, low;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(low, 31U, all);
    carry = zero;
    for (uint32_t first = 0U, remaining = bs; first < bs; first += 64U) {
        const auto active = asc_update_mask_b32(remaining);
        asc_add_scalar(token, reinterpret_cast<vector_uint32_t&>(lane), first, all);
        asc_shiftright_scalar(index, token, int16_t(5), all);
        bits = asc_gather(bitmap, index, active);
        asc_and(shift, token, low, all);
        asc_shiftright(bits, bits, reinterpret_cast<vector_int32_t&>(shift), all);
        asc_and(hit, bits, one, all);
        asc_select(hit, hit, zero, active);
        scan = hit;
        ep16_prefix_sum_regs(scan);
        asc_add(scan, scan, carry, all);
        asc_add_scalar(index, scan, UINT32_MAX, all);
        const auto selected =
            asc_lt_scalar(index, end, asc_ge_scalar(index, begin, asc_ne_scalar(hit, 0U, active)));
        asc_add_scalar(index, index, output_first - begin, all);
        asc_add_scalar(token, token, source * L::kCapacity, all);
        asc_scatter(output, token, index, selected);
        asc_duplicate_scalar(index, 63U, all);
        asc_gather(last, scan, index);
        carry = last;
    }
}

template <class L>
__aicore__ inline void ep16_wait_local_staged(__gm__ uint8_t* local_unbiased, uint32_t wire_epoch,
                                              const layout::EPWorkspaceLayout<L>& mem,
                                              __ubuf__ typename L::ReceiverUBLayout* ub, WorkspaceCleanup<L>& cleanup) {
    for (;;) {
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->stage_flags),
                             reinterpret_cast<__gm__ uint8_t*>(mem.get_stage_done_ptr(local_unbiased, 0U, 0U)), 1U,
                             kTotalSenders * layout::kStageFlagBytes, 0U, 0U, false,
                             asc_load_l2_cache_mode::NOTALLOC_CLEAN, kTotalSenders * layout::kStageFlagBytes,
                             kTotalSenders * layout::kStageFlagBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        bool all_done = true;
        for (uint32_t i = 0U; i < kTotalSenders; ++i) {
            if (ub->stage_flags[i][0] != wire_epoch) {
                all_done = false;
                break;
            }
        }
        if (all_done) break;
        cleanup.step();
    }
}

// Dual-path receiver pipeline (self-rank direct local read, URMA/MEM at +kUrmaOffset, RDMA at +0B).
template <class L>
__aicore__ inline void ep16_receive_full_packets(__gm__ uint8_t* expand_x, __gm__ uint8_t* dynamic_scales,
                                                 __gm__ uint8_t* destination_index, __gm__ uint8_t* local_unbiased,
                                                 uint32_t rank, uint32_t wire_epoch,
                                                 const layout::EPWorkspaceLayout<L>& mem, uint32_t num_pending,
                                                 __ubuf__ typename L::ReceiverUBLayout* ub,
                                                 WorkspaceCleanup<L>& cleanup) {
    const auto recv = mem.get_recv_buffer(local_unbiased);
    uint32_t active_banks = 0U, next_bank = 0U;
    bool local_staged_ready = false;
    while (num_pending) {
        uint32_t deferred = 0U;
        for (uint32_t first = 0U; first < num_pending; first += kReceiverSlots) {
            cleanup.step();
            const uint32_t sampled = math::min(num_pending - first, kReceiverSlots);
            const uint32_t bank = next_bank % kReceiverBanks;
            const uint32_t base = bank * kReceiverSlots;
            const auto event = static_cast<event_t>(bank);
            if (active_banks & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, event);
            active_banks &= ~(1U << bank);

            uint32_t entries[kReceiverSlots];
            uint32_t remote_mask = 0U;
            bool need_local = false;
            for (uint32_t i = 0U; i < sampled; ++i) {
                entries[i] = ub->pending[first + i];
                const uint32_t src = entries[i] / L::kCapacity;
                if (src == rank)
                    need_local = true;
                else
                    remote_mask |= (1U << i);
            }
            if (need_local && !local_staged_ready) {
                ep16_wait_local_staged<L>(local_unbiased, wire_epoch, mem, ub, cleanup);
                local_staged_ready = true;
            }

            // Phase 1: poll only the 32B arrival probes / RDMA flags for remote slots (bypassing L2).
            if (remote_mask) {
                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID7);
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
                for (uint32_t i = 0U; i < sampled; ++i) {
                    const uint32_t src = entries[i] / L::kCapacity;
                    if (src == rank) continue;
                    auto slot_buf = recv.get_token_buffer(entries[i]);
                    asc_copy_gm2ub_align(ub->staging.tokens[base + i],
                                         slot_buf.template get_probe_ptr<__gm__ uint8_t>(0U), L::kTokenProbeCount, 32U,
                                         0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, 512U, 32U);
                    if (!ep16_rdma::SameZone(rank, src)) {
                        asc_copy_gm2ub_align(
                            ub->staging.tokens[base + i] + L::kTokenProbeCount * 32U,
                            math::advance_ptr<__gm__ uint8_t>(slot_buf.template get_base_ptr<__gm__ uint8_t>(),
                                                              L::kRdmaFlagOffset),
                            1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, 32U, 32U);
                    }
                }
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID7);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID7);
                ep16_count_unready_probes_vf<false, true>(
                    ub->probe_results[0], reinterpret_cast<__ubuf__ uint32_t*>(ub->staging.tokens[base]), sampled,
                    L::kTokenProbeCount, L::kTokenUbStride / 4U, 3U, remote_mask);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            }

            uint32_t ready_entries[kReceiverSlots];
            uint32_t count = 0U;
            for (uint32_t i = 0U; i < sampled; ++i) {
                const uint32_t src = entries[i] / L::kCapacity;
                uint32_t mode_flag = 0U;  // 0: URMA/MEM at +kUrmaOffset, 1: RDMA or self at +0B
                if (src == rank) {
                    mode_flag = 1U;
                } else if (ub->probe_results[i][0] == 0U) {
                    mode_flag = 0U;
                } else if (!ep16_rdma::SameZone(rank, src)) {
                    // Check RDMA WireEpoch loaded at +kTokenProbeCount*32 (all 8 words must equal wire_epoch).
                    auto* flag = reinterpret_cast<__ubuf__ uint32_t*>(ub->staging.tokens[base + i] +
                                                                      L::kTokenProbeCount * 32U);
                    bool rdma_ready = true;
                    for (uint32_t w = 0U; w < 8U; ++w) {
                        if (flag[w] != wire_epoch) {
                            rdma_ready = false;
                            break;
                        }
                    }
                    if (!rdma_ready) {
                        ub->pending[deferred++] = entries[i];
                        continue;
                    }
                    mode_flag = 1U;
                } else {
                    ub->pending[deferred++] = entries[i];
                    continue;
                }
                ready_entries[count] = entries[i];
                ub->ready[count][0U] = mode_flag;
                ub->ready[count][1U] = count;
                ++count;
            }
            if (!count) continue;
            // Phase 2: load full wire payloads ONLY for slots whose probes/flags are already verified in HBM.
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID7);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
            for (uint32_t slot = 0U; slot < count; ++slot) {
                const uint32_t src = ready_entries[slot] / L::kCapacity;
                const uint32_t tok = ready_entries[slot] - src * L::kCapacity;
                const bool zero_offset = ub->ready[slot][0U] != 0U;
                if (src == rank) {
                    asc_copy_gm2ub_align(ub->staging.tokens[base + slot], mem.get_staged_payload_ptr(local_unbiased, tok),
                                         1U, L::kPayloadBytes, 0U, 0U, false,
                                         asc_load_l2_cache_mode::NOTALLOC_CLEAN, L::kPayloadBytes, L::kPayloadBytes);
                    asc_copy_gm2ub_align(ub->staging.tokens[base + slot] + L::kPayloadBytes,
                                         reinterpret_cast<__gm__ uint8_t*>(mem.get_urma_control_ptr(local_unbiased, tok)),
                                         1U, layout::kControlBytes, 0U, 0U, false,
                                         asc_load_l2_cache_mode::NOTALLOC_CLEAN, layout::kControlBytes,
                                         layout::kControlBytes);
                } else if (zero_offset) {
                    asc_copy_gm2ub_align(
                        ub->staging.tokens[base + slot],
                        recv.get_token_buffer(ready_entries[slot]).template get_rdma_ptr<__gm__ uint8_t>(), 1U,
                        L::kTokenWireBytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                        L::kTokenWireBytes, L::kTokenWireBytes);
                } else {
                    asc_copy_gm2ub_align(
                        ub->staging.tokens[base + slot] + L::kUrmaOffset,
                        recv.get_token_buffer(ready_entries[slot]).template get_urma_ptr<__gm__ uint8_t>(), 1U,
                        L::kTokenWireBytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                        L::kTokenWireBytes, L::kTokenWireBytes);
                }
            }
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID7);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID7);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
            ++next_bank;

            // Compute output row indices and destination_index tuples for each ready slot.
            for (uint32_t slot = 0U; slot < count; ++slot) {
                const bool zero_offset = ub->ready[slot][0U] != 0U;
                const uint32_t bi = ub->ready[slot][1U];
                const uint32_t base_off = zero_offset ? 0U : L::kUrmaOffset;
                auto* ctrl = reinterpret_cast<__ubuf__ layout::RoutingControl*>(
                    ub->staging.tokens[base + bi] + base_off + L::kPayloadBytes);
                const uint32_t src = ctrl->global_id / L::kCapacity;
                const uint32_t tok = ctrl->global_id - src * L::kCapacity;
                for (uint32_t k = 0U; k < L::kTopK; ++k) {
                    const uint32_t expert = ctrl->expert_id[k];
                    if (expert >= L::kNumExperts || (expert / L::kExpertsPerRank) != rank) {
                        ub->row_keys[base + slot][k] = UINT32_MAX;
                        continue;
                    }
                    const uint32_t local_e = expert - rank * L::kExpertsPerRank;
                    const uint32_t prefix_idx = local_e * L::kNumRanks + src;
                    const uint32_t base_row = (prefix_idx == 0U) ? 0U : ub->prefix[prefix_idx - 1U];
                    ub->row_keys[base + slot][k] = base_row + ctrl->expert_ordinal[k];
                    ub->row_meta[base + slot][k][0] = src;
                    ub->row_meta[base + slot][k][1] = tok;
                    ub->row_meta[base + slot][k][2] = k;
                }
            }
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            for (uint32_t slot = 0U; slot < count; ++slot) {
                const bool zero_offset = ub->ready[slot][0U] != 0U;
                const uint32_t bi = ub->ready[slot][1U];
                const uint32_t base_off = zero_offset ? 0U : L::kUrmaOffset;
                auto* hidden_ub = ub->staging.tokens[base + bi] + base_off;
                auto* sf_ub = hidden_ub + L::kHiddenBytes;
                for (uint32_t k = 0U; k < L::kTopK; ++k) {
                    const uint32_t row = ub->row_keys[base + slot][k];
                    if (row == UINT32_MAX) continue;
                    const uint32_t h = L::kHiddenBytes, s = L::kScaleBytes;
                    asc_copy_ub2gm_align(expand_x + uint64_t(row) * h, hidden_ub, 1U, h,
                                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, h, math::align(h, 32U));
                    if constexpr (L::kScaleBytes)
                        asc_copy_ub2gm_align(dynamic_scales + uint64_t(row) * s, sf_ub, 1U, s,
                                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, s, math::align(s, 32U));
                    asc_copy_ub2gm_align(destination_index + uint64_t(row) * 12U,
                                         reinterpret_cast<__ubuf__ uint8_t*>(ub->row_meta[base + slot][k]), 1U, 12U,
                                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 12U, 32U);
                }
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, event);
            active_banks |= 1U << bank;
        }
        num_pending = deferred;
    }
    for (uint32_t b = 0U; b < kReceiverBanks; ++b)
        if (active_banks & (1U << b)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(b));
}

template <class L>
__aicore__ inline void ep16_receive_packets(__gm__ uint8_t* expand_x, __gm__ uint8_t* dynamic_scales,
                                            __gm__ uint8_t* expert_token_nums, __gm__ uint8_t* send_counts,
                                            __gm__ uint8_t* num_tokens_per_rank_out,
                                            __gm__ uint8_t* destination_index, uint64_t local_unbiased, uint32_t rank,
                                            uint32_t core, uint32_t wire_epoch,
                                            const layout::EPWorkspaceLayout<L>& mem,
                                            __ubuf__ typename L::ReceiverUBLayout* ub, WorkspaceCleanup<L>& cleanup) {
    auto* local_ptr = reinterpret_cast<__gm__ uint8_t*>(local_unbiased);
    auto* frames = mem.get_count_recv_ptr(local_ptr);
    auto* scratch = &ub->control.count;
    while (!ep16_try_count_flags<L, true>(frames, L::kNumRanks, scratch)) cleanup.step();
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->staging.received_counts),
                         reinterpret_cast<__gm__ uint8_t*>(frames), 1U, 8192U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 8192U, 8192U);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const uint32_t receiver = core - kReceiverBegin;
    if (!receiver) {
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(num_tokens_per_rank_out, reinterpret_cast<__ubuf__ uint8_t*>(scratch->result + 8U), 1U,
                             64U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 64U, 64U);
    }
    auto* frames_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub->staging.received_counts);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    ep16_build_source_prefix_vf<L>(frames_ub, ub->source_prefix);
    if (!receiver) ep16_build_expert_prefixes_vf<L>(frames_ub, ub->prefix);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if (!receiver) {
        uint32_t previous = 0U;
        for (uint32_t e = 0U; e < L::kExpertsPerRank; ++e) {
            const uint32_t inclusive = ub->prefix[e * L::kNumRanks + L::kNumRanks - 1U];
            ub->totals[e] = int64_t(inclusive - previous);
            previous = inclusive;
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(send_counts, reinterpret_cast<__ubuf__ uint8_t*>(ub->prefix), 1U, L::kNumExperts * 4U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kNumExperts * 4U,
                             static_cast<uint32_t>(math::align(L::kNumExperts * 4U, 32U)));
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(expert_token_nums, reinterpret_cast<__ubuf__ uint8_t*>(ub->totals), 1U,
                             L::kExpertsPerRank * 8U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             L::kExpertsPerRank * 8U, static_cast<uint32_t>(math::align(L::kExpertsPerRank * 8U, 32U)));
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    const uint32_t total = ub->source_prefix[L::kNumRanks - 1U];
    const uint32_t first_task = total * receiver / kReceiverCount;
    const uint32_t end_task = total * (receiver + 1U) / kReceiverCount;
    const uint32_t num_pending = end_task - first_task;
    if (!num_pending) return;
    uint32_t output_first = 0U, source_begin = 0U;
    if (receiver) ub->prefix[0] = 0U;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    for (uint32_t source = 0U; source < L::kNumRanks; ++source) {
        const uint32_t source_end = ub->source_prefix[source];
        const uint32_t overlap_begin = math::max(first_task, source_begin);
        const uint32_t overlap_end = math::min(end_task, source_end);
        if (overlap_begin < overlap_end) {
            ep16_build_pending_slots_vf<L>(ub->staging.received_counts[source].card_bitmap, ub->pending,
                                           ub->staging.received_counts[source].num_tokens, source,
                                           overlap_begin - source_begin, overlap_end - source_begin, output_first);
            if (receiver) ep16_source_bases_vf<L>(frames_ub, ub->prefix, source);
            output_first += overlap_end - overlap_begin;
        }
        source_begin = source_end;
    }
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    ep16_receive_full_packets<L>(expand_x, dynamic_scales, destination_index, local_ptr, rank, wire_epoch, mem,
                                 num_pending, ub, cleanup);
}

template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenBytes, uint32_t kNumTopk,
          uint32_t kNumExperts, uint32_t kNumVecCores, uint32_t kNumUbBytes, bool kPrequantized, bool kSmoothInt8>
__aicore__ inline void run_ep16_dispatch(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
                                         __gm__ uint8_t* expand_x_out, __gm__ uint8_t* dynamic_scales_out,
                                         __gm__ uint8_t* expert_token_nums_out, __gm__ uint8_t* send_counts_out,
                                         __gm__ uint8_t* destination_index_out, __gm__ uint8_t* pair8_plan_out,
                                         __gm__ uint8_t* num_tokens_per_rank_out, __gm__ uint8_t* input_scales,
                                         __gm__ uint8_t* peer_ptrs, __gm__ uint8_t* rdma_stage_base, uint32_t rank,
                                         uint32_t num_tokens, uint32_t rdma_qps, uint32_t core_idx) {
    static_assert(kNumRanks == 16U, "EP16 requires 16 ranks");
    static_assert(kNumVecCores == kSenderCount + kRelayCount + kReceiverCount,
                  "EP16 requires 16 URMA, 16 RDMA, and 24 receiver cores");
    static_assert(kPrequantized || kSmoothInt8, "EP16 requires FP8 or shared Smooth INT8");
    static_assert(!(kPrequantized && kSmoothInt8), "Smooth INT8 requires BF16 input");
    constexpr uint32_t kNumHiddenElems = kPrequantized ? kNumHiddenBytes : kNumHiddenBytes / sizeof(bfloat16_t);
    constexpr layout::InputMode kInputMode =
        kSmoothInt8 ? layout::InputMode::SharedSmoothInt8 : layout::InputMode::Fp8;
    using L = layout::DispatchLayout<kNumHiddenElems, kNumMaxTokensPerRank, kNumExperts, kNumTopk, kInputMode,
                                     kNumRanks, kNumVecCores>;
    static_assert(sizeof(typename L::DispatchUBLayout) <= kNumUbBytes, "EP16 UB capacity");

    // Undo CommArgs peer*1024B bias so MTE, URMA, and RDMA share exact unbiased symmetric offsets.
    const auto* peer_bases = reinterpret_cast<__gm__ const uint64_t*>(peer_ptrs);
    uint64_t peer_unbiased[16];
    for (uint32_t p = 0U; p < 16U; ++p) peer_unbiased[p] = peer_bases[p] - uint64_t(p) * 1024ULL;
    const uint64_t local_unbiased = peer_unbiased[rank];
    auto* local_ptr = reinterpret_cast<__gm__ uint8_t*>(local_unbiased);

    auto* ub = reinterpret_cast<__ubuf__ typename L::DispatchUBLayout*>(0U);
    auto* phase_address = reinterpret_cast<__gm__ uint32_t*>(
        local_unbiased + kEp16PhaseOffset + uint64_t(core_idx) * kEp16PhaseStride);
    __asc_aicore::asc_dcci_single(phase_address);
    const uint32_t epoch = (*phase_address) + 1U;
    *phase_address = epoch;
    __asc_aicore::asc_dcci_single(phase_address);
    const uint32_t bank = (epoch - 1U) % kEp16DispatchBanks;
    const uint32_t wire_epoch = Ep16WireEpoch(epoch);
    const auto& mem = L::kBanks[bank];
    const auto& retired = L::kBanks[Ep16PreviousBank(bank)];

    uint32_t rdma_percent = 0U, gid_index = 0U, max_send_sge = 4U;
    if (rdma_stage_base != nullptr && rdma_qps >= ep16_rdma::kRoceQpsPerPeer) {
        const uint64_t ctrl_addr = reinterpret_cast<uint64_t>(rdma_stage_base) + ep16_rdma::kControlOffset;
        rdma::detail::flush(ctrl_addr, sizeof(ep16_rdma::ControlHeader));
        const auto* hdr = reinterpret_cast<const __gm__ ep16_rdma::ControlHeader*>(ctrl_addr);
        if (hdr->enabled) {
            gid_index = hdr->gid_index;
            rdma_percent = hdr->offload_percent;
            max_send_sge = hdr->max_send_sge ? hdr->max_send_sge : 4U;
        }
    }

    WorkspaceCleanup<L> cleanup(local_ptr, retired, rank, core_idx, ub);
    if (is_sender(core_idx)) {
        ep16_stage_group_inputs<L>(x, expert_ids, input_scales, local_ptr, rank, core_idx, num_tokens, wire_epoch,
                                   rdma_percent, mem, &ub->workspace.sender, cleanup);
        if (is_urma_sender(core_idx)) {
            ep16_urma_send_and_relay<L>(expert_scales, pair8_plan_out, peer_unbiased, rank, core_idx, num_tokens,
                                        wire_epoch, mem, &ub->workspace.sender, cleanup);
        } else {
            ep16_rdma_send_and_collect<L>(pair8_plan_out, local_unbiased, rdma_stage_base, rank, core_idx, num_tokens,
                                          rdma_percent, gid_index, max_send_sge, mem, &ub->workspace.sender, cleanup);
        }
    } else {
        const uint32_t receiver = core_idx - kReceiverBegin;
        if (receiver < 16U) {
            ep16_publish_counts<L>(expert_ids, peer_unbiased, rank, receiver, mem, num_tokens, &ub->workspace.receiver);
        } else {
            ep16_forward_counts<L>(peer_unbiased, local_unbiased, rank, receiver - 16U, mem, &ub->workspace.receiver,
                                   cleanup);
        }
        ep16_receive_packets<L>(expand_x_out, dynamic_scales_out, expert_token_nums_out, send_counts_out,
                                num_tokens_per_rank_out, destination_index_out, local_unbiased, rank, core_idx,
                                wire_epoch, mem, &ub->workspace.receiver, cleanup);
    }

    cleanup.finish();
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

}  // namespace deep_ep
