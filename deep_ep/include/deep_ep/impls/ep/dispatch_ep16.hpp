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

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#ifdef DEEPEP_EP16_PACKED_TILE4
#include <deep_ep/impls/ep/packed_tile4.hpp>
#endif

namespace deep_ep {

__simd_vf__ inline void ep16_fill_words_vf(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words) {
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

// Cleanup uses private, immutable UB storage and separate DMA event pairs.
// Receive workers split each old source bitmap in two; relay workers split
// the old source token range. Core zero owns the 22 count probes and only
// the plan probes used by the retired bank's paired source.
template <class L>
class WorkspaceCleanup {
    __gm__ uint8_t* local_;
    const layout::EPWorkspaceLayout<L>& mem_;
    __ubuf__ typename L::DispatchUBLayout* ub_;
    uint32_t core_, source_ = 0U, cursor_ = 0U, end_ = 0U;
    bool bitmap_loaded_ = false;

public:
    __aicore__ inline void reset_token(layout::TokenLayout<> token, __ubuf__ uint8_t* reset) {
        asc_copy_ub2gm_align(token.template get_base_ptr<__gm__ uint8_t>(), reset, L::kPayloadProbeCount, 32U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, 32U);
    }

    __aicore__ inline WorkspaceCleanup(__gm__ uint8_t* local, const layout::EPWorkspaceLayout<L>& mem,
                                       uint32_t rank, uint32_t core, __ubuf__ typename L::DispatchUBLayout* ub)
        : local_(local), mem_(mem), ub_(ub), core_(core) {
        if (core == 0U) {
            source_ = rank ^ 8U;
            end_ = 22U + uint32_t(kPlanAreaBytes / 512U);
        } else if (core >= kReceiverBegin) {
            const uint32_t receiver = core - kReceiverBegin;
            source_ = receiver / 2U;
            cursor_ = L::kCapacity * (receiver % 2U) / 2U;
            end_ = L::kCapacity * (receiver % 2U + 1U) / 2U;
        } else if (core >= kSenderCount) {
            const uint32_t relay = core - kSenderCount;
            source_ = rank ^ kRelayPairedRankBit;
            cursor_ = L::kCapacity * relay / kRelayCount;
            end_ = L::kCapacity * (relay + 1U) / kRelayCount;
        }
        if (cursor_ < end_) {
            ep16_fill_words_vf(ub_->reset_pattern[0], kEp16TokenSentinel, L::kTokenProbeCount * 8U);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
        }
    }

    __aicore__ inline bool step() {
        if (cursor_ == end_) return false;
        auto* reset = reinterpret_cast<__ubuf__ uint8_t*>(ub_->reset_pattern);
        if (core_ == 0U) {
            if (!bitmap_loaded_) {
                // The Count head can already be reset. Its immutable body
                // retains the retired source BS, including an empty source.
                // Unused plan suffixes were either seeded or cleared on the
                // previous use of this bank, so they need no repeated write.
                auto* length = math::advance_ptr<__gm__ uint8_t>(
                    mem_.get_count_recv_ptr(local_, source_), offsetof(layout::CountFrame, card_tokens));
                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID6);
                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID6);
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_->bitmap), length, 1U, 32U,
                                     0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID6);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID6);
                const uint32_t old_bs = math::min(ub_->bitmap[1], L::kCapacity);
                end_ = 22U + math::ceil_div(old_bs, kPlanTokens);
                bitmap_loaded_ = true;
            }
            const uint32_t stop = math::min(cursor_ + 8U, end_);
            for (; cursor_ < stop; ++cursor_) {
                auto* frame = cursor_ < L::kNumRanks
                    ? reinterpret_cast<__gm__ uint8_t*>(mem_.get_count_recv_ptr(local_, cursor_))
                    : (cursor_ < L::kNumRanks + 6U
                        ? reinterpret_cast<__gm__ uint8_t*>(mem_.get_count_relay_ptr(local_, cursor_ - L::kNumRanks))
                        : mem_.get_plan_ptr(local_, cursor_ - L::kNumRanks - 6U));
                asc_copy_ub2gm_align(frame, reset, 1U, 32U,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
            }
        } else {
            const bool mirror = core_ < kReceiverBegin;
            if (!bitmap_loaded_) {
                auto* frame = mem_.get_count_recv_ptr(local_, source_);
                auto* bitmap = math::advance_ptr<__gm__ uint8_t>(
                    frame, mirror ? offsetof(layout::CountFrame, card_tokens)
                                  : offsetof(layout::CountFrame, card_bitmap));
                const uint32_t bytes = mirror ? 32U : 64U;
                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID6);
                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID6);
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_->bitmap), bitmap, 1U, bytes,
                                     0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
                asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID6);
                asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID6);
                if (mirror) {
                    end_ = math::min(end_, ub_->bitmap[1]);
                    cursor_ = math::min(cursor_, end_);
                }
                bitmap_loaded_ = true;
            }
            if (mirror) {
                const uint32_t stop = math::min(cursor_ + 8U, end_);
                for (; cursor_ < stop; ++cursor_) {
                    const auto token = mem_.get_mirror_buffer(local_).get_token_buffer(cursor_);
                    reset_token(token, reset);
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
                const auto token = mem_.get_recv_buffer(local_).get_token_buffer(source_, cursor_);
                reset_token(token, reset);
                ++cursor_;
                ++issued;
            }
        }
        return cursor_ < end_;
    }

    __aicore__ inline void finish() {
        while (step()) {}
    }
};

template <bool SaveLengths = false>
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
        // Each sampled 32 B contributes its first uint32 readiness probe.
        vector_uint32_t values = asc_gather(probes + row * stride_words, index, active);
        const auto unready = asc_eq_scalar(values, kEp16TokenSentinel, active);
        if constexpr (SaveLengths) {
            // The high half of the ready Count head carries source BS.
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
    // Retire the Scalar reader of source lengths before replacing the snapshot.
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(scratch->flags),
                         reinterpret_cast<__gm__ uint8_t*>(slot), count, 32U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), 32U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ep16_count_unready_probes_vf<SaveLengths>(scratch->result, scratch->flags[0], 1U, count, words);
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
    vector_uint32_t token, k, index, value, local, found, shifted,
        token_total, counts, reduced, zero, one, wrap, invalid,
        bitmap, weights, position, bit_mask;
    asc_mul_scalar(token, reinterpret_cast<vector_uint32_t&>(lanes),
                   ((1U << 20U) + L::kTopK - 1U) / L::kTopK, all);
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
        // Only the final lane of each TopK group contributes one token.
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
        // The card bitmap uses one final lane per token.
        asc_and(index, position, bit_mask, all);
        asc_shiftleft(weights, one, reinterpret_cast<vector_int32_t&>(index), all);
        for (uint16_t half = 0U; half < (batch_tokens + 31U) / 32U; ++half) {
            if (first + uint32_t(half) * 32U >= bs) continue;
            auto selected = last;
            if constexpr (batch_tokens > 32U)
                selected = asc_and(selected, asc_lt_scalar(token, uint32_t(half + 1U) * 32U,
                                        asc_ge_scalar(token, uint32_t(half) * 32U, all)), all);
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
    // Replace dirty capacity tails without overlapping the computed bitmap words.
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
    // Count, padding and bitmap stores are disjoint, so no V barrier
    // is needed between clearing the frame and publishing its computed fields.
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
        const auto match = asc_lt_scalar(value, first_expert + experts,
                                         asc_ge_scalar(value, first_expert, active));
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

// Pair8 records retain the upstream ABI: masks at +0, eight weights at +32,
// seven 64 B records per 512 B frame; the first mask is its readiness probe.
template <class L>
__simd_vf__ inline void Ep16PairMasksVF(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes,
                                       uint32_t count, uint32_t ownFirst) {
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

template <class L>
__aicore__ inline void Ep16PublishPairPlans(
    __gm__ uint8_t* expert_scales, __gm__ uint8_t* pair8_plan,
    __gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t worker,
    uint32_t bs, __ubuf__ typename L::ReceiverUBLayout* ub,
    const layout::EPWorkspaceLayout<L>& mem) {
    const uint32_t blocks = math::ceil_div(bs, kPlanTokens);
    const uint32_t first = blocks * worker / L::kNumRanks;
    const uint32_t end = blocks * (worker + 1U) / L::kNumRanks;
    if (first == end) {
        // Count publication still owns its frame before the next role reuses staging.
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        return;
    }
    const uint32_t own_first = (rank >> 3U) * (L::kNumExperts / 2U);
    // Independent scratch: the just-issued count DMA may still read
    // its frame, and masks still read the original route array.
    auto* span = ub->staging.counts.plans[0];
    auto* routes = ub->staging.counts.routes;
    ep16_fill_words_vf(reinterpret_cast<__ubuf__ uint32_t*>(span), 0U, (end - first) * 128U);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    for (uint32_t block = first; block < end; ++block) {
        const uint32_t token = block * kPlanTokens;
        const uint32_t count = math::min(kPlanTokens, bs - token);
        auto* frame = span + (block - first) * 512U;
        asc_copy_gm2ub_align(frame + 32U, expert_scales + uint64_t(token) * L::kWeightBytes,
                             count, L::kWeightBytes, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kWeightBytes, kPlanRecordBytes);
        Ep16PairMasksVF<L>(reinterpret_cast<__ubuf__ uint32_t*>(frame),
                           routes + token * L::kTopK, count, own_first);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const auto peer = reinterpret_cast<__gm__ uint8_t*>(peer_bases[rank ^ 8U]);
    auto* wire = mem.get_plan_ptr(peer, first);
    asc_copy_ub2gm_align(wire + 32U, span + 32U, end - first, 480U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, 512U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    asc_copy_ub2gm_align(wire, span, end - first, 32U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, 512U);
    constexpr uint32_t records_bytes = kPlanRecordBytes * kPlanTokens;
    const uint32_t full = math::min(end, bs / kPlanTokens) - first;
    auto* own = pair8_plan + first * records_bytes;
    if (full)
        asc_copy_ub2gm_align(own, span, full, records_bytes,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, records_bytes, 512U);
    if (full != end - first) {
        const uint32_t tail = (bs % kPlanTokens) * kPlanRecordBytes;
        asc_copy_ub2gm_align(own + full * records_bytes, span + full * 512U, 1U, tail,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, tail, tail);
    }
    // Following relay/receive work can immediately reuse this UB.
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

template <class L>
__aicore__ inline void Ep16CollectContiguousPairPlans(
    __gm__ uint8_t* pair8_plan, uint64_t local, uint32_t worker, uint32_t bs,
    __ubuf__ typename L::ReceiverUBLayout* ub,
    const layout::EPWorkspaceLayout<L>& mem, WorkspaceCleanup<L>& cleanup) {
    constexpr uint32_t full_bytes = kPlanTokens * kPlanRecordBytes;
    constexpr uint32_t max_blocks =
        math::ceil_div(math::ceil_div(L::kCapacity, kPlanTokens), kSenderCount);
    static_assert(max_blocks <= L::kNumRanks);
    static_assert(max_blocks * full_bytes <= sizeof(ub->staging));
    const uint32_t blocks = math::ceil_div(bs, kPlanTokens);
    const uint32_t first = blocks * worker / kSenderCount;
    const uint32_t end = blocks * (worker + 1U) / kSenderCount;
    if (first == end) return;
    const uint32_t full_blocks = math::min(end, bs / kPlanTokens) - first;
    const uint32_t first_token = first * kPlanTokens;
    const uint32_t bytes = (math::min(bs, end * kPlanTokens) - first_token) * kPlanRecordBytes;
    auto* base = reinterpret_cast<__gm__ uint8_t*>(local);
    auto* incoming = mem.get_plan_ptr(base, first);
    while (!ep16_try_count_flags<L>(reinterpret_cast<__gm__ layout::CountFrame*>(incoming),
                                   end - first, &ub->control.count)) {
        cleanup.step();
    }
    auto* packed = reinterpret_cast<__ubuf__ uint8_t*>(&ub->staging);
    if (full_blocks)
        asc_copy_gm2ub_align(packed, incoming, full_blocks, full_bytes, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, full_bytes);
    const uint32_t full_total = full_blocks * full_bytes;
    const uint32_t tail = bytes - full_total;
    if (tail)
        asc_copy_gm2ub_align(packed + full_total, mem.get_plan_ptr(base, first + full_blocks),
                             1U, tail, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, tail, tail);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(pair8_plan + (L::kCapacity + first_token) * kPlanRecordBytes, packed, 1U, bytes,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

template <class L>
__aicore__ inline uint32_t Ep16NumTokensForSource(uint64_t local, uint32_t source,
                                                  __ubuf__ typename L::ReceiverUBLayout* ub,
                                                  const layout::EPWorkspaceLayout<L>& mem,
                                                  WorkspaceCleanup<L>& cleanup) {
    auto* frame = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(local), source);
    while (!ep16_try_count_flags<L>(frame, 1U, &ub->control.count)) cleanup.step();
    return ub->control.count.flags[0][0] >> kEp16CountTokenShift;
}

template <class L>
__aicore__ inline void ep16_publish_counts(__gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
                                           __gm__ uint8_t* pair8_plan,
                                           __gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t core,
                                           const layout::EPWorkspaceLayout<L>& mem, uint32_t bs,
                                           __ubuf__ typename L::ReceiverUBLayout* ub, WorkspaceCleanup<L>& cleanup) {
    using Wire = typename L::Wire;
    const uint32_t target = core - kSenderCount, paired = rank ^ kRelayPairedRankBit;
    auto* counts = &ub->staging.counts;
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&counts->frame);
    ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), counts->routes, bs);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    ep16_prepare_count_frame_vf<L>(counts->routes, bs, target, &counts->frame);
#ifdef DEEPEP_EP16_PACKED_TILE4
    constexpr bool cross = false;  // Publish directly to the final count slot.
#else
    const bool cross = Wire::is_two_hop(rank, target);
#endif
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    auto* output = cross ? mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[paired]),
                                                   Wire::get_relay_index(rank, target))
                         : mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[target]), rank);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output), frame, 1U, 512U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), sizeof(layout::CountFrame));
    Ep16PublishPairPlans<L>(expert_scales, pair8_plan, peer_bases, rank, target, bs, ub, mem);
}

template <class L>
__aicore__ inline void ep16_forward_counts(__gm__ const uint64_t* peer_bases, uint64_t local, uint32_t rank,
                                           uint32_t core, const layout::EPWorkspaceLayout<L>& mem,
                                           __ubuf__ typename L::ReceiverUBLayout* ub, WorkspaceCleanup<L>& cleanup) {
    using Wire = typename L::Wire;
    const uint32_t index = core - kCountProducerEnd, paired = rank ^ kRelayPairedRankBit;
    auto* incoming = mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(local), index);
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&ub->staging.counts.frame);
    while (!ep16_try_count_flags<L>(incoming, 1U, &ub->control.count)) {
        cleanup.step();
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(frame, reinterpret_cast<__gm__ uint8_t*>(incoming), 1U, sizeof(layout::CountFrame), 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), sizeof(layout::CountFrame));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    auto* output = mem.get_count_recv_ptr(
        reinterpret_cast<__gm__ uint8_t*>(peer_bases[Wire::get_two_hop_target_rank(paired, index)]), paired);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output), frame, 1U, 512U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), sizeof(layout::CountFrame));
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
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
        // Zero tail values cannot discard a maximum from an earlier block.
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
    // Padding writes only UB and keeps the GM read bounded to this field.
    asc_copy_gm2ub_align(output, input, 1U, bytes, 0U, padding, padding != 0U,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, padded_bytes);
}

template <class L>
__aicore__ inline void ep16_prefetch_bf16(__gm__ uint8_t* x, __ubuf__ typename L::SenderUB* ub, uint32_t token) {
    const auto lane = token & 1U;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->input[lane]),
                         math::advance_ptr<__gm__ uint8_t>(x, uint64_t(token) * L::kHiddenElems * 2U),
                         1U, L::kHiddenElems * 2U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kHiddenElems * 2U,
                         static_cast<uint32_t>(math::align(L::kHiddenElems * 2U, 32U)));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
}

template <class L>
__aicore__ inline void ep16_send_packets(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids,
                                         __gm__ uint8_t* input_scales, __gm__ const uint64_t* peer_bases, uint32_t rank,
                                         uint32_t core, const layout::EPWorkspaceLayout<L>& mem, uint32_t bs,
                                         __ubuf__ typename L::SenderUB* ub, WorkspaceCleanup<L>& cleanup) {
    using Wire = typename L::Wire;
    const uint32_t each = bs / kSenderCount, extra = bs % kSenderCount;
    const uint32_t first_token = core * each + math::min(core, extra);
    const uint32_t num_tokens = each + static_cast<uint32_t>(core < extra);
    if (!num_tokens) return;
    auto* routes = ub->state.routes;
    auto* seen = ub->state.seen;
    const uint32_t paired = rank ^ kRelayPairedRankBit;
    ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), routes, bs);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    for (uint32_t first_expert = 0U; first_expert < L::kNumExperts; first_expert += 64U)
        ep16_count_expert_hits_vf(routes, first_token * L::kTopK, first_expert,
                                  math::min(L::kNumExperts - first_expert, 64U), seen + first_expert);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
        // One shared table per sender core, one quantization per source token.
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->smooth),
                             reinterpret_cast<__gm__ uint8_t*>(input_scales), 1U, L::kHiddenElems * 4U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kHiddenElems * 4U,
                             static_cast<uint32_t>(math::align(L::kHiddenElems * 4U, 32U)));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    const layout::UbTokenBuffer<L> tokens(math::advance_ptr<void>(ub->tokens[0], 0U), 1U, kLocalBatchTokens);
    uint32_t pending_slots = 0U;
    // Initialize each slot once; MTE3 completion protects every later reuse.
    for (uint32_t slot = 0U; slot < num_tokens && slot < kLocalBatchTokens; ++slot)
        ep16_fill_words_vf(
            math::advance_ptr<__ubuf__ uint32_t>(
                tokens.get_token_buffer(slot).template get_hidden_ptr<__ubuf__ uint8_t>(), L::kHiddenBytes), 0U,
            (L::kTokenValidBytes - L::kHiddenBytes) / 4U);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8)
        ep16_prefetch_bf16<L>(x, ub, first_token);
    uint32_t next_slot = 0U;
#ifdef DEEPEP_EP16_PACKED_TILE4
    static_assert(L::kNumExperts == 384 && L::kTopK == 8 && L::kHiddenElems == 3584 &&
                  L::kInputMode == layout::InputMode::Fp8 && L::kScaleBytes == 112);
    static_assert(L::Wire::kExpertIdPhysical == packed_tile4::kShortBytes);
    uint32_t masks[packed_tile4::kTile]{}, full_rows = 0;
#endif
    for (uint32_t token = first_token; token < first_token + num_tokens; ++token) {
        if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8)
            if (token + 1U < first_token + num_tokens) ep16_prefetch_bf16<L>(x, ub, token + 1U);
        cleanup.step();
#ifndef DEEPEP_EP16_PACKED_TILE4
        uint32_t direct_targets[L::kTopK], direct_count = 0U;
#endif
        uint32_t trailer_experts[8], expert_ordinals[8], duplicate_cards = 0U, relay_targets = 0U;
        for (uint32_t k = 0U; k < 8U; ++k) {
            trailer_experts[k] = Wire::kInvalidExpertId;
            expert_ordinals[k] = Wire::kInvalidExpertOrdinal;
        }
        {
            uint32_t destinations = 0U;
            for (uint32_t k = 0U; k < L::kTopK; ++k) {
                const uint32_t expert = routes[token * L::kTopK + k];
                if (expert >= L::kNumExperts) {
                    trailer_experts[k] = Wire::kInvalidExpertId;
                    continue;
                }
                trailer_experts[k] = expert;
                // Every TopK occurrence gets its expert row before card deduplication.
                expert_ordinals[k] = seen[expert]++;
                const uint32_t dest = expert / L::kExpertsPerRank, bit = 1U << dest;
                if (destinations & bit) { duplicate_cards |= bit; continue; }
                destinations |= bit;
#ifndef DEEPEP_EP16_PACKED_TILE4
                if (Wire::is_two_hop(rank, dest)) relay_targets |= bit;
                if (!Wire::is_two_hop(rank, dest))
                    direct_targets[direct_count++] = dest;
#endif
            }
#ifdef DEEPEP_EP16_PACKED_TILE4
            masks[next_slot % packed_tile4::kTile] = destinations;
#endif
        }
        const uint32_t slot = next_slot++ % kLocalBatchTokens;
        const auto packet = tokens.get_token_buffer(slot);
        if (pending_slots & (1U << slot)) {
            // Scalar replaces the identity before MTE2 loads the
            // payload, so the slot's completion must gate Scalar itself.
            asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
            pending_slots &= ~(1U << slot);
        }
        // The slot is retired before its new identity or payload is written.
        {
            auto* ordinals = packet.template get_expert_ordinals_ptr<__ubuf__ uint32_t>();
            for (uint32_t p = 0U; p < 4U; ++p)
                ordinals[p] = expert_ordinals[p * 2U] | (expert_ordinals[p * 2U + 1U] << 16U);
        }
        {
            auto* ids = packet.template get_expert_ids_ptr<__ubuf__ uint32_t>();
            for (uint32_t p = 0U; p < 4U; ++p)
                ids[p] = trailer_experts[p * 2U] | (trailer_experts[p * 2U + 1U] << 16U);
            *packet.template get_global_id_ptr<__ubuf__ uint32_t>() = rank * L::kCapacity + token;
            packet.template get_global_id_ptr<__ubuf__ uint32_t>()[1U] = duplicate_cards;
            packet.template get_global_id_ptr<__ubuf__ uint32_t>()[2U] = relay_targets;
        }
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
            const auto lane = token & 1U;
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
            auto* products = ub->products;
            auto* scalar = ub->scalar;
            auto* quantized = packet.template get_hidden_ptr<__ubuf__ int8_t>();
            ep16_compute_products_vf(scalar, products, reinterpret_cast<__ubuf__ bfloat16_t*>(ub->input[lane]), ub->smooth,
                                     L::kHiddenElems);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            const float maximum = scalar[0];
            const float alpha = maximum == 0.0f ? 0.0f : 127.0f / maximum;
            const float dequant = maximum == 0.0f ? 0.0f : 1.0f / alpha;
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            if (maximum == 0.0f)
                ep16_fill_words_vf(reinterpret_cast<__ubuf__ uint32_t*>(quantized), 0U, L::kHiddenElems / 4U);
            else
                ep16_quantize_products_vf(quantized, products, alpha, L::kHiddenElems);
            *packet.template get_sf_ptr<__ubuf__ float>() = dequant;
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        } else {
            ep16_read_local_field(math::advance_ptr<__gm__ uint8_t>(x, static_cast<uint64_t>(token) * L::kHiddenBytes),
                                  packet.template get_hidden_ptr<__ubuf__ uint8_t>(), L::kHiddenBytes);
            if constexpr (L::kScaleBytes > 0U)
                ep16_read_local_field(
                    math::advance_ptr<__gm__ uint8_t>(input_scales, static_cast<uint64_t>(token) * L::kScaleBytes),
                    packet.template get_sf_ptr<__ubuf__ uint8_t>(), L::kScaleBytes);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
#ifdef DEEPEP_EP16_PACKED_TILE4
        // The scale load zero-pads those last 16 bytes. Retire MTE2 before the
        // scalar encoder reuses them; the S -> MTE3 event below publishes them.
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const bool full = packed_tile4::encode(reinterpret_cast<__ubuf__ uint16_t*>(
            packet.template get_base_ptr<__ubuf__ uint8_t>() + packed_tile4::kCodeOffset),
            trailer_experts, expert_ordinals);
        const uint32_t bit = 1U << (slot % packed_tile4::kTile);
        full_rows = (full_rows & ~bit) | (full ? bit : 0U);
#endif
        {
            // Scalar publishes routing identity for every emitted token.
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        }
#ifndef DEEPEP_EP16_PACKED_TILE4
        for (uint32_t k = 0U; k < direct_count; ++k) {
            const uint32_t target = direct_targets[k];
            const auto output = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_bases[target]))
                                    .get_token_buffer(rank, token);
            asc_copy_ub2gm_align(output.template get_base_ptr<__gm__ uint8_t>(),
                                 packet.template get_base_ptr<__ubuf__ uint8_t>(), 1U, L::kTokenWireBytes,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kTokenWireBytes, L::kTokenWireBytes);
        }
#endif
        constexpr uint32_t kRows = kLocalBatchTokens / 2U;
        if ((slot + 1U) % kRows == 0U || token + 1U == first_token + num_tokens) {
            const uint32_t base = slot / kRows * kRows;
            const uint32_t rows = slot + 1U - base;
#ifdef DEEPEP_EP16_PACKED_TILE4
            static_assert(kRows == packed_tile4::kTile);
            uint32_t targets = 0U;
            for (uint32_t r = 0; r < rows; ++r) targets |= masks[r];
            while (targets) {
                const uint32_t dst = uint32_t(__builtin_ctz(targets)), bit = 1U << dst;
                targets &= targets - 1U;
                auto output = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_bases[dst]));
                for (uint32_t r = 0; r < rows;) {
                    if (!(masks[r] & bit)) { ++r; continue; }
                    const uint32_t first = r++;
                    while (r < rows && (masks[r] & bit)) ++r;
                    const uint32_t n = r - first, run_mask = ((1U << n) - 1U) << first;
                    const uint32_t bytes = (run_mask & full_rows) ? L::kTokenWireBytes : packed_tile4::kShortBytes;
                    const auto head = output.get_token_buffer(rank, token + 1U - rows + first);
                    asc_copy_ub2gm_align(head.template get_base_ptr<__gm__ uint8_t>(), ub->tokens[base + first],
                                         n, bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                         L::kTokenGmStride, L::kTokenUbStride);
                }
            }
#else
            const auto output = mem.get_mirror_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_bases[paired]))
                                    .get_token_buffer(token + 1U - rows);
            asc_copy_ub2gm_align(output.template get_base_ptr<__gm__ uint8_t>(), ub->tokens[base],
                                 rows, L::kTokenWireBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 L::kTokenGmStride, L::kTokenUbStride);
#endif
            for (uint32_t row = base; row <= slot; ++row) {
                asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(row));
                pending_slots |= 1U << row;
            }
        }
    }
    for (uint32_t slot = 0U; slot < kLocalBatchTokens; ++slot)
        if (pending_slots & (1U << slot)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
}

template <class L>
__aicore__ inline void ep16_relay_packet_tiles(__gm__ const uint64_t* peers, uint32_t rank,
                                               const layout::EPWorkspaceLayout<L>& mem,
                                               uint32_t first, uint32_t count,
                                               __ubuf__ typename L::SenderUB* ub,
                                               WorkspaceCleanup<L>& cleanup) {
    constexpr uint32_t kTile = kLocalBatchTokens / 2U, kBytes = L::kSlotBytes;
    static_assert(kTile <= 8U && L::kTokenUbStride == kBytes);
    const auto mirror = mem.get_mirror_buffer(reinterpret_cast<__gm__ uint8_t*>(peers[rank]));
    uint32_t next = 0U, active = 0U;
    for (uint32_t token = first; token < first + count; token += kTile) {
        const uint32_t rows = math::min(kTile, first + count - token);
        uint32_t pending = (1U << rows) - 1U;
        do {
            cleanup.step();
            const uint32_t bank = next++ & 1U, base = bank * kTile;
            const auto done = static_cast<event_t>(bank);
            if (active & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, done);
            active &= ~(1U << bank);
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            for (uint32_t todo = pending; todo;) {
                const uint32_t row = uint32_t(__builtin_ctz(todo));
                uint32_t run = 1U;
                while (row + run < rows && (todo & (1U << (row + run)))) ++run;
                todo &= ~(((1U << run) - 1U) << row);
                asc_copy_gm2ub_align(ub->tokens[base + row],
                                     mirror.get_token_buffer(token + row).template get_base_ptr<__gm__ uint8_t>(),
                                     run, kBytes, 0U, 0U, false,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     L::kTokenGmStride, L::kTokenUbStride);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            // Test all chunks in the payload snapshot that will be
            // forwarded. Later attempts only reload the remaining rows.
            ep16_count_unready_probes_vf(ub->state.poll.result,
                reinterpret_cast<__ubuf__ uint32_t*>(ub->tokens[base]), rows,
                L::kTokenProbeCount, kBytes / 4U, L::kProbeWordShift, pending);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            static_assert(kTile == 4U);
            uint64_t by_row = 0U;
            uint32_t destinations = 0U;
            for (uint32_t todo = pending; todo; todo &= todo - 1U) {
                const uint32_t row = uint32_t(__builtin_ctz(todo));
                if (ub->state.poll.result[row * 8U]) continue;
                pending &= ~(1U << row);
                const layout::TokenLayout<> packet(
                    L::kHiddenElems, L::kInputMode, math::advance_ptr<uint8_t>(ub->tokens[base + row], 0U));
                const uint32_t mask = packet.template get_global_id_ptr<__ubuf__ uint32_t>()[2U];
                destinations |= mask;
                by_row |= uint64_t(mask) << (row * 16U);
            }
            for (uint32_t dests = destinations; dests; dests &= dests - 1U) {
                const uint32_t target = uint32_t(__builtin_ctz(dests));
                const uint64_t column = (by_row >> target) & 0x0001000100010001ULL;
                // Gather one bit per row; the high 16-bit digit has no carries.
                uint32_t todo = uint32_t((column * 0x0001000200040008ULL) >> 48U);
                const auto out = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(peers[target]));
                while (todo) {
                    const uint32_t row = uint32_t(__builtin_ctz(todo));
                    uint32_t run = 1U;
                    while (row + run < kTile && (todo & (1U << (row + run)))) ++run;
                    todo &= ~(((1U << run) - 1U) << row);
                    const auto dst = out.get_token_buffer(rank ^ kRelayPairedRankBit, token + row);
                    asc_copy_ub2gm_align(dst.template get_base_ptr<__gm__ uint8_t>(), ub->tokens[base + row],
                                         run, kBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                         L::kTokenGmStride, L::kTokenUbStride);
                }
            }
            if (destinations) {
                asc_sync_notify(PIPE_MTE3, PIPE_S, done);
                active |= 1U << bank;
            }
        } while (pending);
    }
    for (uint32_t bank = 0U; bank < 2U; ++bank)
        if (active & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(bank));
}

template <class L>
__aicore__ inline void ep16_relay_packets(__gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t core,
                                          const layout::EPWorkspaceLayout<L>& mem,
                                          __ubuf__ typename L::SenderUB* ub, WorkspaceCleanup<L>& cleanup) {
    const uint32_t relay_core = core - kSenderCount;
    // Partition the paired source's actual length, including empty sources.
    auto* source_count = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[rank]),
                                               rank ^ kRelayPairedRankBit);
    auto* scratch_count = reinterpret_cast<__ubuf__ typename L::CountPollUB*>(ub->tokens[0]);
    while (!ep16_try_count_flags<L>(source_count, 1U, scratch_count)) cleanup.step();
    const uint32_t bs = scratch_count->flags[0][0] >> kEp16CountTokenShift;
    const uint32_t each = bs / kRelayCount, extra = bs % kRelayCount;
    const uint32_t first_token = relay_core * each + math::min(relay_core, extra);
    const uint32_t num_tokens = each + static_cast<uint32_t>(relay_core < extra);
    if (!num_tokens) return;
    ep16_relay_packet_tiles<L>(peer_bases, rank, mem, first_token, num_tokens, ub, cleanup);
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
    // Match the inclusive-prefix indexing used by expansion, but compute
    // only the source columns assigned to this receiver.
    uint32_t experts = L::kExpertsPerRank;
    const auto active = asc_update_mask_b32(experts);
    asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), L::kNumRanks, all);
    asc_add_scalar(index, index, source - 1U, all);
    const auto selected = asc_ne_scalar(index, UINT32_MAX, active);
    asc_select(index, index, zero, selected);
    asc_scatter(output, base, index, selected);
}

template <class L>
__simd_vf__ inline void ep16_build_pending_slots_vf(__ubuf__ uint32_t* bitmap, __ubuf__ uint32_t* output,
                                                     uint32_t bs, uint32_t source, uint32_t begin, uint32_t end,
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
        const auto selected = asc_lt_scalar(index, end,
            asc_ge_scalar(index, begin, asc_ne_scalar(hit, 0U, active)));
        asc_add_scalar(index, index, output_first - begin, all);
        asc_add_scalar(token, token, source * L::kCapacity, all);
        asc_scatter(output, token, index, selected);
        asc_duplicate_scalar(index, 63U, all);
        asc_gather(last, scan, index);
        carry = last;
    }
}

template <class L>
__simd_vf__ inline void ep16_expand_batch_vf(__ubuf__ uint8_t* packets, __ubuf__ uint32_t* prefix,
                                             __ubuf__ uint32_t* ready,
                                             __ubuf__ uint32_t* rows, __ubuf__ uint32_t* meta,
                                             uint32_t count, uint32_t rank, bool unique = false) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    uint32_t words = count * L::kTopK;
    const auto active = asc_update_mask_b32(words);
    vector_uint32_t batch_token, token_base, packet_base, k;
    asc_mul_scalar(batch_token, reinterpret_cast<vector_uint32_t&>(lane),
                   ((1U << 20U) + L::kTopK - 1U) / L::kTopK, all);
    asc_shiftright_scalar(batch_token, batch_token, int16_t(20), all);
    asc_mul_scalar(token_base, batch_token, L::kTopK, all);
    asc_sub(k, reinterpret_cast<vector_uint32_t&>(lane), token_base, all);
    asc_mul_scalar(packet_base, batch_token, 8U, all);
    asc_add_scalar(packet_base, packet_base, 1U, all);
    packet_base = asc_gather(ready, packet_base, active);
    asc_mul_scalar(packet_base, packet_base, L::kTokenUbStride / 4U, all);
    vector_uint32_t word, shift, route, local, card, index, zero, one, low, invalid, current, row,
        source, expert_ordinal, token;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(low, 0xFFFFU, all);
    asc_duplicate_scalar(invalid, UINT32_MAX, all);
    asc_shiftright_scalar(word, k, int16_t(1), all);
    asc_add(word, word, packet_base, all);
    auto* ids = reinterpret_cast<__ubuf__ uint32_t*>(
        packets + L::Wire::kExpertIdPhysical);
    route = asc_gather(ids, word, active);
    asc_and(shift, k, one, all);
    asc_shiftleft_scalar(shift, shift, int16_t(4), all);
    asc_shiftright(route, route, reinterpret_cast<vector_int32_t&>(shift), all);
    asc_and(route, route, low, all);
    auto* global_ids = reinterpret_cast<__ubuf__ uint32_t*>(
        packets + L::Wire::kGlobalIdPhysical);
    vector_uint32_t global_id;
    global_id = asc_gather(global_ids, packet_base, active);
    if constexpr ((L::kCapacity & (L::kCapacity - 1U)) == 0U) {
        asc_shiftright_scalar(source, global_id, int16_t(layout::ceil_log2(L::kCapacity)), all);
    } else {
        // global_id < 16*M: the reciprocal is exact throughout the supported domain.
        asc_mul_scalar(source, global_id, ((1U << 24U) + L::kCapacity - 1U) / L::kCapacity, all);
        asc_shiftright_scalar(source, source, int16_t(24), all);
    }
    asc_mul_scalar(token, source, L::kCapacity, all);
    asc_sub(token, global_id, token, all);
    asc_shiftright_scalar(word, k, int16_t(1), all);
    asc_add(word, word, packet_base, all);
    auto* ordinals = reinterpret_cast<__ubuf__ uint32_t*>(
        packets + L::Wire::kExpertOrdinalPhysical);
    expert_ordinal = asc_gather(ordinals, word, active);
    asc_shiftright(expert_ordinal, expert_ordinal, reinterpret_cast<vector_int32_t&>(shift), all);
    asc_and(expert_ordinal, expert_ordinal, low, all);
    const auto valid = asc_lt_scalar(route, L::kNumExperts, active);
    asc_mul_scalar(card, route, ((1U << 20U) + L::kExpertsPerRank - 1U) / L::kExpertsPerRank, all);
    asc_shiftright_scalar(card, card, int16_t(20), all);
    const auto here = asc_eq_scalar(card, rank, valid);
    asc_add_scalar(local, route, 0U - rank * L::kExpertsPerRank, all);
    asc_mul_scalar(index, local, L::kNumRanks, all);
    asc_add(index, index, source, all);
    asc_add_scalar(index, index, UINT32_MAX, all);
    // The first expert/source has no prior prefix; all masked lanes use a safe index.
    const auto first = asc_eq_scalar(index, UINT32_MAX, here);
    asc_select(index, index, zero, here);
    asc_select(index, zero, index, first);
    current = asc_gather(prefix, index, here);
    asc_select(current, zero, current, first);
    asc_add(row, current, expert_ordinal, all);
    if (unique) {
        asc_mul_scalar(index, batch_token, 8U, all);
        asc_scatter(rows, row, index, here);
        asc_scatter(rows + 1U, k, index, here);
    } else {
        asc_select(row, row, invalid, here);
        asc_mul_scalar(index, batch_token, 8U, all);
        asc_add(index, index, k, all);
        asc_scatter(rows, row, index, active);
    }

    asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), 8U, all);
    asc_scatter(meta, source, index, here);
    asc_scatter(meta + 1U, token, index, here);
    asc_scatter(meta + 2U, k, index, here);
}

template <class L>
__aicore__ inline void ep16_receive_full_packets(__gm__ uint8_t* expand_x, __gm__ uint8_t* dynamic_scales,
                                                 __gm__ uint8_t* destination_index, uint32_t rank,
                                                 layout::GmTokenBuffer<L> recv,
                                                 uint32_t num_pending, __ubuf__ typename L::ReceiverUBLayout* ub,
                                                 WorkspaceCleanup<L>& cleanup) {
    constexpr auto load_bytes = L::kSlotBytes;
    uint32_t active_banks = 0U, next_bank = 0U;
    while (num_pending) {
        uint32_t deferred = 0U;
        for (uint32_t first = 0U; first < num_pending; first += kReceiverSlots) {
            cleanup.step();
            const uint32_t sampled = math::min(num_pending - first, kReceiverSlots);
            const uint32_t bank = next_bank % kReceiverBanks, base = bank * kReceiverSlots;
            const auto event = static_cast<event_t>(bank);
            if (active_banks & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, event);
            active_banks &= ~(1U << bank);
            uint32_t entries[kReceiverSlots];
            for (uint32_t i = 0U; i < sampled; ++i) entries[i] = ub->pending[first + i];
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID7);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
            for (uint32_t i = 0U; i < sampled; ++i)
                asc_copy_gm2ub_align(ub->staging.tokens[base + i], recv.get_token_buffer(entries[i]).template get_base_ptr<__gm__ uint8_t>(),
                                     1U, load_bytes, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     load_bytes, L::kTokenUbStride);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
            ep16_count_unready_probes_vf(ub->probe_results[0],
                reinterpret_cast<__ubuf__ uint32_t*>(ub->staging.tokens[base]), sampled,
                L::kTokenProbeCount, L::kTokenUbStride / 4U, L::kProbeWordShift);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            uint32_t count = 0U, duplicate = 0U;
            for (uint32_t i = 0U; i < sampled; ++i) {
                if (ub->probe_results[i][0]) {
                    ub->pending[deferred++] = entries[i];
                    continue;
                }
                ub->ready[count++][1U] = i;
                const layout::TokenLayout<> token(L::kHiddenElems, L::kInputMode,
                    math::advance_ptr<uint8_t>(ub->staging.tokens[base + i], 0U));
#ifdef DEEPEP_EP16_PACKED_TILE4
                // Decode only the acquired UB snapshot. The GM pitch, all
                // original data-as-flag probes and output handle remain stock.
                packed_tile4::decode(reinterpret_cast<__ubuf__ uint16_t*>(
                    token.template get_base_ptr<__ubuf__ uint8_t>() + packed_tile4::kCodeOffset),
                    token.template get_expert_ids_ptr<__ubuf__ uint16_t>(),
                    token.template get_expert_ordinals_ptr<__ubuf__ uint16_t>(),
                    token.template get_global_id_ptr<__ubuf__ uint32_t>(), entries[i]);
#endif
                duplicate |= token.template get_global_id_ptr<__ubuf__ uint32_t>()[1U];
            }
            if (!count) continue;
            ++next_bank;
            const bool unique = (duplicate & (1U << rank)) == 0U;
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            ep16_expand_batch_vf<L>(ub->staging.tokens[base], ub->prefix, ub->ready[0],
                ub->row_keys[base], ub->row_meta[base][0], count, rank, unique);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            for (uint32_t slot = 0U; slot < count; ++slot) {
                const layout::TokenLayout<> token(
                    L::kHiddenElems, L::kInputMode,
                    math::advance_ptr<uint8_t>(ub->staging.tokens[base + ub->ready[slot][1U]], 0U));
                for (uint32_t i = 0U; i < (unique ? 1U : L::kTopK); ++i) {
                    const uint32_t k = unique ? ub->row_keys[base + slot][1] : i;
                    const uint32_t row = ub->row_keys[base + slot][unique ? 0U : k];
                    if (row == UINT32_MAX) continue;
                    const uint32_t h = L::kHiddenBytes, s = L::kScaleBytes;
                    asc_copy_ub2gm_align(expand_x + uint64_t(row) * h, token.template get_hidden_ptr<__ubuf__ uint8_t>(), 1U, h,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, h, math::align(h, 32U));
                    if constexpr (L::kScaleBytes)
                        asc_copy_ub2gm_align(dynamic_scales + uint64_t(row) * s, token.template get_sf_ptr<__ubuf__ uint8_t>(), 1U, s,
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, s, math::align(s, 32U));
                    asc_copy_ub2gm_align(destination_index + uint64_t(row) * 12U,
                        reinterpret_cast<__ubuf__ uint8_t*>(ub->row_meta[base + slot][k]),
                        1U, 12U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 12U, 32U);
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
                                            __gm__ uint8_t* destination_index, uint64_t local, uint32_t rank,
                                            uint32_t core, const layout::EPWorkspaceLayout<L>& mem,
                                            __ubuf__ typename L::ReceiverUBLayout* ub, WorkspaceCleanup<L>& cleanup) {
    auto* frames = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(local));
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
        // This Count snapshot stays immutable until the source lengths retire.
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(num_tokens_per_rank_out, reinterpret_cast<__ubuf__ uint8_t*>(scratch->result + 8U),
                             1U, 64U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 64U, 64U);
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
    // All row bases must retire before payload loads replace received_counts.
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    const auto recv = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(local));
    ep16_receive_full_packets<L>(expand_x, dynamic_scales, destination_index, rank, recv, num_pending, ub, cleanup);
}

template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenBytes, uint32_t kNumTopk,
          uint32_t kNumExperts, uint32_t kNumVecCores, uint32_t kNumUbBytes, bool kPrequantized, bool kSmoothInt8>
__aicore__ inline void run_ep16_dispatch(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
                                         __gm__ uint8_t* expand_x_out, __gm__ uint8_t* dynamic_scales_out,
                                         __gm__ uint8_t* expert_token_nums_out, __gm__ uint8_t* send_counts_out,
                                         __gm__ uint8_t* destination_index_out, __gm__ uint8_t* pair8_plan_out,
                                         __gm__ uint8_t* num_tokens_per_rank_out,
                                         __gm__ uint8_t* input_scales,
                                         __gm__ uint8_t* peer_ptrs, uint32_t rank, uint32_t num_tokens,
                                         uint32_t core_idx) {
    static_assert(kNumRanks == 16U, "EP16 Group4 requires 16 ranks");
    static_assert(kNumVecCores == kSenderCount + kRelayCount + kReceiverCount,
                  "EP16 Group4 requires 12 sender, 12 relay, and 32 receiver cores");
    static_assert(kPrequantized || kSmoothInt8, "EP16 Group4 requires FP8 or shared Smooth INT8");
    static_assert(!(kPrequantized && kSmoothInt8), "Smooth INT8 requires BF16 input");
    constexpr uint32_t kNumHiddenElems = kPrequantized ? kNumHiddenBytes : kNumHiddenBytes / sizeof(bfloat16_t);
    constexpr layout::InputMode kInputMode =
        kSmoothInt8 ? layout::InputMode::SharedSmoothInt8 : layout::InputMode::Fp8;
    using L = layout::DispatchLayout<kNumHiddenElems, kNumMaxTokensPerRank, kNumExperts, kNumTopk, kInputMode, kNumRanks,
                         kNumVecCores>;
    static_assert(sizeof(typename L::DispatchUBLayout) <= kNumUbBytes, "EP16 UB capacity");

    const auto* peer_bases = reinterpret_cast<__gm__ const uint64_t*>(peer_ptrs);
    const uint64_t local = peer_bases[rank];

    auto* ub = reinterpret_cast<__ubuf__ typename L::DispatchUBLayout*>(0U);
    auto* phase_address = reinterpret_cast<__gm__ uint32_t*>(
        local + kEp16PhaseOffset + uint64_t(core_idx) * kEp16PhaseStride);
    const uint32_t bank = *phase_address;
    const auto& mem = L::kBanks[bank];
    const auto& retired = L::kBanks[Ep16PreviousBank(bank)];
    *phase_address = Ep16NextBank(bank);
    __asc_aicore::asc_dcci_single(phase_address);
    WorkspaceCleanup<L> cleanup(reinterpret_cast<__gm__ uint8_t*>(local), retired, rank, core_idx, ub);
    if (is_sender(core_idx)) {
        ep16_send_packets<L>(x, expert_ids, input_scales, peer_bases, rank, core_idx, mem, num_tokens,
                             &ub->workspace.sender, cleanup);
        auto* receiver = &ub->workspace.receiver;
        const uint32_t peer_bs = Ep16NumTokensForSource<L>(local, rank ^ 8U, receiver, mem, cleanup);
        Ep16CollectContiguousPairPlans<L>(pair8_plan_out, local, core_idx, peer_bs, receiver, mem, cleanup);
    } else {
        if (core_idx < kCountProducerEnd) {
            ep16_publish_counts<L>(expert_ids, expert_scales, pair8_plan_out,
                                   peer_bases, rank, core_idx, mem, num_tokens,
                                   &ub->workspace.receiver, cleanup);
        } else if (core_idx < kCountRelayEnd) {
#ifndef DEEPEP_EP16_PACKED_TILE4
            ep16_forward_counts<L>(peer_bases, local, rank, core_idx, mem, &ub->workspace.receiver, cleanup);
#endif
        }
        if (core_idx < kReceiverBegin) {
#ifndef DEEPEP_EP16_PACKED_TILE4
            ep16_relay_packets<L>(peer_bases, rank, core_idx, mem, &ub->workspace.sender, cleanup);
#endif
        } else {
            ep16_receive_packets<L>(expand_x_out, dynamic_scales_out, expert_token_nums_out, send_counts_out,
                                    num_tokens_per_rank_out,
                                    destination_index_out, local, rank, core_idx,
                                    mem, &ub->workspace.receiver, cleanup);
        }
    }
    // No cleanup barrier precedes count publication. Each core completes its
    // own retired-bank writes before the next kernel on the Session stream.
    cleanup.finish();
    // Complete retired-bank DMA and the Scalar phase publication before the next invocation.
    // The next invocation runs on the same stream after every core exits.
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

}  // namespace deep_ep
