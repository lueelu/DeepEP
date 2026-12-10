#pragma once

#include <cstdint>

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
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <deep_ep/layout/ep/ep16_hybrid.hpp>

namespace deep_ep {

__simd_vf__ inline void ep16_fill_words_vf(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words) {
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

__simd_vf__ inline void ep16_prepare_epoch_vf(__ubuf__ uint32_t* output, __ubuf__ uint32_t* input) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t source, value;
    vector_int32_t index;
    asc_loadalign(source, input);
    asc_duplicate_scalar(index, 0, all);
    asc_gather(value, source, reinterpret_cast<vector_uint32_t&>(index));
    asc_add_scalar(value, value, 1U, all);
    const auto wrapped = asc_eq_scalar(value, 0U, all);
    asc_duplicate_scalar_merge(value, 1U, wrapped);
    asc_storealign(output, value, all);
}

__simd_vf__ inline void ep16_copy_epoch_vf(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* epoch) {
    vector_uint32_t values;
    asc_loadalign(values, epoch);
    uint32_t words = 8U;
    asc_storealign(dst, values, asc_update_mask_b32(words));
}

__simd_vf__ inline void ep16_count_epoch_vf(__ubuf__ uint32_t* output, __ubuf__ uint32_t* flags,
                                            __ubuf__ uint32_t* epoch, uint32_t rows, uint32_t words_per_row,
                                            uint32_t stride_words) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    vector_uint32_t expected;
    asc_loadalign(expected, epoch);
    for (uint32_t row = 0U; row < rows; ++row) {
        vector_uint32_t total;
        asc_duplicate_scalar(total, 0U, all);
        for (uint32_t offset = 0U, remaining = words_per_row; offset < words_per_row; offset += 64U) {
            const auto active = asc_update_mask_b32(remaining);
            vector_uint32_t values, matches;
            asc_loadalign(values, flags + row * stride_words + offset);
            const auto equal =
                asc_eq(reinterpret_cast<vector_int32_t&>(values), reinterpret_cast<vector_int32_t&>(expected), active);
            asc_duplicate_scalar(matches, 0U, all);
            asc_duplicate_scalar_merge(matches, 1U, equal);
            asc_add(total, total, matches, all);
        }
        vector_uint32_t reduced;
        asc_reduce_sum(reduced, total, all);
        asc_storealign(output + row * 8U, reduced, one);
    }
}

__simd_vf__ inline void ep16_count_unready_probes_vf(__ubuf__ uint32_t* output, __ubuf__ uint32_t* probes,
                                                     uint32_t rows, uint32_t blocks, uint32_t stride_words) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto active = asc_update_mask_b32(blocks);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index;
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(3), all);
    for (uint32_t row = 0U; row < rows; ++row) {
        // Each sampled 32 B contributes its first uint32 readiness probe.
        vector_uint32_t values = asc_gather(probes + row * stride_words, index, active);
        const auto unready = asc_eq_scalar(values, kEp16TokenSentinel, active);
        vector_uint32_t matches, total;
        asc_duplicate_scalar(matches, 0U, all);
        asc_duplicate_scalar_merge(matches, 1U, unready);
        asc_reduce_sum(total, matches, all);
        asc_storealign(output + row * 8U, total, one);
    }
}

template <class L>
__aicore__ inline void ep16_sample_token_probes(typename L::GMToken token, typename L::UBSample output) {
    // Sample one readiness word per logical 512 B chunk. Read the final chunk
    // in full so Scalar can decode metadata before the later payload load finishes.
    if constexpr (L::kLocalFragments > 1U)
        asc_copy_gm2ub_align(output.get_base_ptr(), token.get_base_ptr(), L::kLocalFragments - 1U, 32U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, 32U);
    asc_copy_gm2ub_align(output.get_header_ptr(), token.get_header_ptr(), 1U, L::kSampledMetadataBytes, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kSampledMetadataBytes,
                         L::kSampledMetadataBytes);
}

template <class L>
__aicore__ inline void ep16_read_routes(uint64_t address, __ubuf__ uint32_t* routes, uint32_t bs) {
    if ((bs * L::kTopK) % 64U) {
        ep16_fill_words_vf(routes, UINT32_MAX, static_cast<uint32_t>(Align(bs * L::kWeightBytes, 256U)) / 4U);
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

__aicore__ inline bool ep16_try_count_flags(__gm__ Ep16CountFrame* slot, uint32_t count,
                                            __ubuf__ Ep16CountPollUB* scratch, __ubuf__ uint32_t* epoch) {
    const uint32_t words = count * 8U;
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(scratch->flags),
                         reinterpret_cast<__gm__ uint8_t*>(slot->epoch), count, 32U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(Ep16CountFrame), 32U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ep16_count_epoch_vf(scratch->result, scratch->flags[0], epoch, 1U, words, words);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    return scratch->result[0] == words;
}

template <class L>
__simd_vf__ inline void ep16_prepare_count_frame_vf(__ubuf__ uint32_t* input, uint32_t bs, uint32_t source,
                                                    uint32_t target, __ubuf__ Ep16CountFrame* frame,
                                                    __ubuf__ uint32_t* epoch) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto all_half = asc_create_mask_b16(PAT_ALL);
    uint32_t packed_lanes = 64U, one_word = 1U;
    const auto packed_mask = asc_update_mask_b8(packed_lanes);
    const auto one_mask = asc_update_mask_b32(one_word);
    constexpr uint32_t batch_tokens = 64U >> ceil_log2(L::kTopK);
    const uint32_t first_expert = target * L::kExpertsPerRank;
    const bool paired = target == (source ^ kRelayPairedRankBit);
    vector_int32_t lanes = asc_arange(0);
    vector_uint16_t histogram, packed16;
    vector_uint8_t packed8;
    vector_uint32_t token, k, index, value, local, found, shifted, relay, rank, group, bit,
        token_total, half_total, counts, reduced, zero, one, wrap, invalid,
        bitmap, mirror_bitmap, weights, position, two, bit_mask;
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
    asc_duplicate_scalar(two, 2U, all);
    asc_duplicate_scalar(bit_mask, 31U, all);
    token_total = half_total = bitmap = mirror_bitmap = zero;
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
        if (paired) {
            const auto valid = asc_lt_scalar(value, L::kNumExperts, active);
            asc_mul_scalar(rank, value, ((1U << 20U) + L::kExpertsPerRank - 1U) / L::kExpertsPerRank, all);
            asc_shiftright_scalar(rank, rank, int16_t(20), all);
            asc_and(bit, rank, two, all);
            asc_shiftright_scalar(group, rank, int16_t(2), all);
            const auto cross = asc_and(asc_ne_scalar(bit, source & 2U, valid),
                                       asc_ne_scalar(group, source / 4U, valid), all);
            asc_select(relay, one, zero, cross);
        }
        // Only the final lane of each TopK group contributes one token.
        for (uint16_t step = 1U; step < L::kTopK; step <<= 1U) {
            asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lanes), 64U - step, all);
            asc_and(index, index, wrap, all);
            const auto within = asc_ge_scalar(k, uint32_t(step), all);
            asc_gather(shifted, found, index);
            asc_select(shifted, shifted, zero, within);
            asc_or(found, found, shifted, all);
            if (paired) {
                asc_gather(shifted, relay, index);
                asc_select(shifted, shifted, zero, within);
                asc_or(relay, relay, shifted, all);
            }
        }
        const auto last = asc_eq_scalar(k, L::kTopK - 1U, active);
        asc_select(found, found, zero, last);
        asc_add(token_total, token_total, found, all);
        asc_add_scalar(position, token, first, all);
        asc_select(shifted, found, zero, asc_lt_scalar(position, bs / 2U, active));
        asc_add(half_total, half_total, shifted, all);
        // Card and relay bitmaps share the route load and one final lane per token.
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
            if (paired) {
                asc_select(shifted, weights, zero, asc_ne_scalar(relay, 0U, selected));
                asc_reduce_sum(reduced, shifted, all);
                asc_or(mirror_bitmap, mirror_bitmap, reduced, all);
            }
            if (batch_tokens >= 32U || (first + batch_tokens) % 32U == 0U || first + batch_tokens >= bs) {
                asc_duplicate_scalar(index, (first + uint32_t(half) * 32U) / 32U, all);
                asc_scatter(frame->card_bitmap, bitmap, index, one_mask);
                if (paired)
                    asc_scatter(math::advance_ptr<__ubuf__ uint32_t>(frame, L::Wire::kMirrorBitmapOffset),
                                mirror_bitmap, index, one_mask);
                bitmap = mirror_bitmap = zero;
            }
        }
    }
    asc_unpack_lower(counts, histogram);
    // Replace dirty capacity tails without overlapping the computed bitmap words.
    uint32_t bitmap_words = 16U, reserved_words = 16U;
    asc_storealign(frame->card_bitmap, zero,
                   asc_ge_scalar(lanes, int32_t((bs + 31U) / 32U), asc_update_mask_b32(bitmap_words)));
    asc_storealign(frame->reserved, zero, asc_update_mask_b32(reserved_words));
    asc_reduce_sum(reduced, token_total, all);
    asc_duplicate_scalar(index, 0U, all);
    asc_gather(reduced, reduced, index);
    uint32_t card_words = 8U;
    asc_storealign(frame->card_tokens, reduced, asc_ne_scalar(lanes, int32_t(1), asc_update_mask_b32(card_words)));
    asc_reduce_sum(reduced, half_total, all);
    asc_duplicate_scalar(index, 1U, all);
    asc_scatter(frame->card_tokens, reduced, index, one_mask);
    const uint32_t bitmap_begin = L::Wire::kMirrorBitmapOffset / 4U;
    const uint32_t bitmap_end = bitmap_begin + (bs + 31U) / 32U;
    asc_select(counts, counts, zero, asc_lt_scalar(reinterpret_cast<vector_uint32_t&>(lanes), L::kExpertsPerRank, all));
    // Count, padding, bitmap and epoch stores are disjoint, so no V barrier
    // is needed between clearing the frame and publishing its computed fields.
    for (uint32_t offset = 0U; offset < 80U; offset += 64U) {
        asc_add_scalar(position, reinterpret_cast<vector_uint32_t&>(lanes), offset, all);
        auto active = asc_lt_scalar(position, 80U, all);
        if (paired) {
            const auto before_bitmap = asc_lt_scalar(position, bitmap_begin, all);
            const auto after_bitmap = asc_ge_scalar(position, bitmap_end, all);
            active = asc_and(active, asc_or(before_bitmap, after_bitmap, all), all);
        }
        if (offset == 0U)
            asc_storealign(frame->counts + offset, counts, active);
        else
            asc_storealign(frame->counts + offset, zero, active);
    }
    vector_uint32_t expected;
    asc_loadalign(expected, epoch);
    uint32_t epoch_words = 8U;
    asc_storealign(frame->epoch, expected, asc_update_mask_b32(epoch_words));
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
// seven 64 B records per 512 B frame and eight epoch words at +480.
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

// Combine also rotates magic; plan mailboxes rotate with the Dispatch epoch.
__aicore__ inline uint64_t Ep16PlanInbox(uint32_t epoch, uint32_t block) {
    return uint64_t(epoch & 1U) * kWindowBytes + kPair8PlanInbox + uint64_t(block) * 512U;
}

template <class L>
__aicore__ inline void Ep16PublishPairPlans(__gm__ uint8_t* expert_scales, __gm__ uint8_t* pair8_plan,
                                            __gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t worker,
                                            uint32_t bs, __ubuf__ uint32_t* routes, __ubuf__ uint8_t* frame,
                                            __ubuf__ uint32_t* epoch) {
    // Retire the count DMA before its UB frame is reused, including idle workers.
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (worker * kPlanTokens >= bs) return;
    const uint32_t generation = epoch[0];
    const uint32_t ownFirst = (rank >> 3U) * (L::kNumExperts / 2U);
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(frame);
    for (uint32_t block = worker; block * kPlanTokens < bs; block += kRanks) {
        const uint32_t first = block * kPlanTokens;
        const uint32_t count = math::min(kPlanTokens, bs - first);
        const uint32_t bytes = count * kPlanRecordBytes;
        ep16_fill_words_vf(words, 0U, 128U);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        // The wire always reserves eight weights; unused K<8 slots stay zero.
        asc_copy_gm2ub_align(frame + 32U, expert_scales + uint64_t(first) * L::kWeightBytes,
                             count, L::kWeightBytes, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kWeightBytes, kPlanRecordBytes);
        Ep16PairMasksVF<L>(words, routes + first * L::kTopK, count, ownFirst);
        ep16_copy_epoch_vf(words + 120U, epoch);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(peer_bases[rank ^ 8U] + Ep16PlanInbox(generation, block)), frame, 1U, 512U,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, 512U);
        asc_copy_ub2gm_align(pair8_plan + first * kPlanRecordBytes, frame, 1U, bytes,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
}

// Collect only after this worker has drained its relay/receiver payload work.
// A delayed peer plan therefore cannot stall expert reception.
template <class L>
__aicore__ inline void Ep16CollectPairPlans(__gm__ uint8_t* pair8_plan, uint64_t local, uint32_t rank,
                                            const typename L::BankLayout& mem, uint32_t worker, uint32_t bs,
                                            uint32_t generation, __ubuf__ uint8_t* frame,
                                            __ubuf__ Ep16CountPollUB* scratch, __ubuf__ uint32_t* epoch) {
    auto* peer_count = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(local), rank ^ 8U);
    while (!ep16_try_count_flags(peer_count, 1U, scratch, epoch)) {
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(frame,
                         math::advance_ptr<__gm__ uint8_t>(peer_count, offsetof(Ep16CountFrame, card_tokens)),
                         1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const uint32_t peer_bs = reinterpret_cast<__ubuf__ uint32_t*>(frame)[1];
    for (uint32_t block = worker; block * kPlanTokens < peer_bs; block += kRanks) {
        const uint32_t first = block * kPlanTokens;
        const uint32_t bytes = math::min(kPlanTokens, peer_bs - first) * kPlanRecordBytes;
        auto* incoming = reinterpret_cast<__gm__ Ep16CountFrame*>(local + Ep16PlanInbox(generation, block));
        while (!ep16_try_count_flags(incoming, 1U, scratch, epoch)) {
        }
        if (first < bs) {
            const uint32_t write_bytes = math::min(bytes, (bs - first) * kPlanRecordBytes);
            asc_copy_gm2ub_align(frame, reinterpret_cast<__gm__ uint8_t*>(incoming), 1U, write_bytes, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, write_bytes, write_bytes);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(pair8_plan + (bs + first) * kPlanRecordBytes, frame, 1U, write_bytes,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, write_bytes, write_bytes);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
}

template <class L>
__aicore__ inline void ep16_publish_counts(__gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
                                           __gm__ uint8_t* pair8_plan,
                                           __gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t core,
                                           const typename L::BankLayout& mem, uint32_t bs, bool rdma_enabled,
                                           __ubuf__ typename L::CountUB* ub, __ubuf__ uint32_t* epoch) {
    using Wire = typename L::Wire;
    const uint32_t target = core - kSenderCount, paired = rank ^ kRelayPairedRankBit;
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&ub->frame);
    ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), ub->routes, bs);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    ep16_prepare_count_frame_vf<L>(ub->routes, bs, rank, target, &ub->frame, epoch);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    // Publish source rank's own token count so peers with heterogeneous BS can size Relay/Receiver/Plan loops.
    ub->frame.card_tokens[1] = bs;
    if (target == paired && rdma_enabled && ep16_hybrid::PercentX2(bs) > 0U) {
        const uint32_t pct = ep16_hybrid::PercentX2(bs);
        auto* mb = reinterpret_cast<__ubuf__ uint32_t*>(frame + Wire::kMirrorBitmapOffset);
        for (uint32_t g = 0U; g < ep16_hybrid::kGroups; ++g) {
            const auto grp = ep16_hybrid::Group(bs, g * ep16_hybrid::kPeers);
            const uint32_t end = grp.first + grp.count;
            uint32_t acc = 0U;
            for (uint32_t w = grp.first >> 5U; w <= ((end - 1U) >> 5U); ++w) {
                const uint32_t w_lo = w << 5U;
                const uint32_t lo_bit = grp.first > w_lo ? (grp.first - w_lo) : 0U;
                const uint32_t hi_bit = end < w_lo + 32U ? (end - w_lo) : 32U;
                uint32_t word = mb[w];
                const uint32_t range_mask = (hi_bit == 32U ? ~0U : ((1U << hi_bit) - 1U)) & (~0U << lo_bit);
                uint32_t active = word & range_mask;
                if (!active) continue;
                uint32_t clear_mask = 0U;
                while (active) {
                    const uint32_t bit = active & (~active + 1U);
                    active ^= bit;
                    acc += pct;
                    if (acc >= 200U) {
                        acc -= 200U;
                        clear_mask |= bit;
                    }
                }
                if (clear_mask) mb[w] = word & ~clear_mask;
            }
        }
    }
    const bool cross = Wire::is_two_hop(rank, target);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    auto* output = cross ? mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[paired]),
                                                   Wire::get_relay_index(rank, target))
                         : mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[target]), rank);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output), frame, 1U, 512U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(Ep16CountFrame), sizeof(Ep16CountFrame));
    Ep16PublishPairPlans<L>(expert_scales, pair8_plan, peer_bases, rank, target, bs, ub->routes, frame, epoch);
}

template <class L>
__aicore__ inline void ep16_forward_counts(__gm__ const uint64_t* peer_bases, uint64_t local, uint32_t rank,
                                           uint32_t core, const typename L::BankLayout& mem,
                                           __ubuf__ typename L::ReceiverUB* ub, __ubuf__ uint32_t* epoch) {
    using Wire = typename L::Wire;
    const uint32_t index = core - kCountProducerEnd, paired = rank ^ kRelayPairedRankBit;
    auto* incoming = mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(local), index);
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&ub->staging.counts.frame);
    while (!ep16_try_count_flags(incoming, 1U, &ub->control.count, epoch)) {
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(frame, reinterpret_cast<__gm__ uint8_t*>(incoming), 1U, sizeof(Ep16CountFrame), 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(Ep16CountFrame), sizeof(Ep16CountFrame));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    auto* output = mem.get_count_recv_ptr(
        reinterpret_cast<__gm__ uint8_t*>(peer_bases[Wire::get_two_hop_target_rank(paired, index)]), paired);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output), frame, 1U, 512U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(Ep16CountFrame), sizeof(Ep16CountFrame));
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
    const uint32_t padded_bytes = static_cast<uint32_t>(Align(bytes, 32U));
    const uint8_t padding = static_cast<uint8_t>(padded_bytes - bytes);
    // Padding writes only UB and keeps the GM read bounded to this field.
    asc_copy_gm2ub_align(output, input, 1U, bytes, 0U, padding, padding != 0U,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, padded_bytes);
}

// Vectorized single-SGE (64B) HNS-1825 WRITE batch encoder (4 WRs per 64-lane register).
// Produces wire-identical bytes to rdma::encode_write() with tail-only CQE signaling.
__simd_vf__ inline void ep16_encode_write_batch_vf(
    __ubuf__ uint32_t* out, __ubuf__ uint32_t* tasks, uint32_t count,
    uint32_t sq_head, uint32_t wr_head, uint32_t sq_depth,
    uint32_t remote_key, uint32_t local_key, uint32_t slot_bytes,
    uint64_t remote_base, uint64_t local_group_base) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const vector_int32_t lane = asc_arange(0);
    vector_uint32_t zero, one, word_mask, wr_mask, desc_mask, depth_vec, mask_lo8, mask_hi8;
    vector_uint32_t wr_offset, word, wr_index, packed, selection0, slot, words;
    vector_uint32_t val, t0, t1, header, unit_prod, delta_lo, delta_hi, lo, hi, carry_vec;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(word_mask, 15U, all);
    asc_duplicate_scalar(wr_mask, 3U, all);
    asc_duplicate_scalar(desc_mask, 0xFFFFFFU, all);
    asc_duplicate_scalar(depth_vec, sq_depth, all);
    asc_duplicate_scalar(mask_lo8, 0x00FF00FFU, all);
    asc_duplicate_scalar(mask_hi8, 0xFF00FF00U, all);
    asc_shiftright_scalar(wr_offset, reinterpret_cast<const vector_uint32_t&>(lane), int16_t(4), all);
    asc_and(word, reinterpret_cast<const vector_uint32_t&>(lane), word_mask, all);

    const uint32_t rem_base_lo = static_cast<uint32_t>(remote_base);
    const uint32_t rem_base_hi = static_cast<uint32_t>(remote_base >> 32U);
    const uint32_t loc_base_lo = static_cast<uint32_t>(local_group_base);
    const uint32_t loc_base_hi = static_cast<uint32_t>(local_group_base >> 32U);
    const uint32_t lkey_mask = local_key & 0xFFFFFF00U;
    const uint32_t sge_lkey = (local_key & 0x3FFFFFFFU) | 0x80000000U;
    const uint32_t slot_units256 = slot_bytes >> 8U;

#define EP16_WQE_FIELD(COL, REG)                                         \
    do {                                                                 \
        const auto m_ = asc_eq_scalar(word, uint32_t(COL), all);         \
        asc_select(words, REG, words, m_);                               \
    } while (0)
#define EP16_WQE_CONST(COL, VAL)                                         \
    do {                                                                 \
        asc_duplicate_scalar(val, uint32_t(VAL), all);                   \
        EP16_WQE_FIELD(COL, val);                                        \
    } while (0)

    for (uint32_t base = 0U; base < count; base += 4U) {
        const uint32_t batch_wrs = count - base < 4U ? count - base : 4U;
        uint32_t active_words = batch_wrs * 16U;
        asc_add_scalar(wr_index, wr_offset, base, all);
        const auto valid_wr = asc_lt_scalar(wr_index, count, all);
        const auto is_tail = asc_eq_scalar(wr_index, count - 1U, all);

        packed = asc_gather(tasks, wr_index, valid_wr);
        asc_select(packed, packed, zero, valid_wr);
        asc_shiftright_scalar(selection0, packed, int16_t(24), all);
        asc_and(slot, packed, desc_mask, all);
        asc_shiftright_scalar(slot, slot, int16_t(4), all);

        asc_duplicate_scalar(words, 0U, all);

        // Word 0: owner | signaled/opcode | wr_seq(1-SGE = 2)
        asc_add_scalar(val, wr_index, sq_head, all);
        asc_and(val, val, depth_vec, all);
        const auto owner_hi = asc_ne_scalar(val, 0U, all);
        asc_duplicate_scalar(t0, 0xC0000000U, all);
        asc_duplicate_scalar(t1, 0x40000000U, all);
        asc_select(header, t0, t1, owner_hi);
        asc_duplicate_scalar(t0, 0x00A40000U, all);
        asc_duplicate_scalar(t1, 0x00240000U, all);
        asc_select(val, t0, t1, is_tail);
        asc_or(header, header, val, all);
        asc_add_scalar(val, wr_index, wr_head, all);
        asc_and(val, val, wr_mask, all);
        asc_shiftleft_scalar(val, val, int16_t(12), all);
        asc_add_scalar(val, val, 2U, all);
        asc_or(header, header, val, all);
        EP16_WQE_FIELD(0, header);

        EP16_WQE_CONST(1, 0x10000000U);

        asc_duplicate_scalar(t0, 0x24000000U, all);
        asc_duplicate_scalar(t1, 0x04000000U, all);
        asc_select(val, t0, t1, is_tail);
        EP16_WQE_FIELD(4, val);

        EP16_WQE_CONST(5, slot_bytes);

        // Words 8, 9: remote_base + (slot * slot_units256) * 256
        asc_mul_scalar(unit_prod, slot, slot_units256, all);
        asc_shiftleft_scalar(delta_lo, unit_prod, int16_t(8), all);
        asc_shiftright_scalar(delta_hi, unit_prod, int16_t(24), all);
        asc_add_scalar(lo, delta_lo, rem_base_lo, all);
        const auto rem_carry = asc_lt(lo, delta_lo, all);
        asc_select(carry_vec, one, zero, rem_carry);
        asc_add(hi, delta_hi, carry_vec, all);
        asc_add_scalar(hi, hi, rem_base_hi, all);
        EP16_WQE_FIELD(8, hi);
        EP16_WQE_FIELD(9, lo);

        EP16_WQE_CONST(10, remote_key);
        EP16_WQE_CONST(11, lkey_mask);

        // Words 12, 13: local_group_base + selection0 * kMaxPacketBytes
        asc_mul_scalar(delta_lo, selection0, ep16_hybrid::kMaxPacketBytes, all);
        asc_add_scalar(lo, delta_lo, loc_base_lo, all);
        const auto loc_carry = asc_lt(lo, delta_lo, all);
        asc_select(carry_vec, one, zero, loc_carry);
        asc_add_scalar(hi, carry_vec, loc_base_hi, all);
        EP16_WQE_FIELD(12, hi);
        EP16_WQE_FIELD(13, lo);

        EP16_WQE_CONST(14, slot_bytes);
        EP16_WQE_CONST(15, sge_lkey);

        // Parallel host-to-big-endian byte swap (be32) across all 64 lanes.
        asc_shiftright_scalar(t0, words, int16_t(8), all);
        asc_and(t0, t0, mask_lo8, all);
        asc_shiftleft_scalar(t1, words, int16_t(8), all);
        asc_and(t1, t1, mask_hi8, all);
        asc_or(words, t0, t1, all);
        asc_shiftright_scalar(t0, words, int16_t(16), all);
        asc_shiftleft_scalar(t1, words, int16_t(16), all);
        asc_or(words, t0, t1, all);

        asc_storealign(out + base * 16U, words, asc_update_mask_b32(active_words));
    }

#undef EP16_WQE_CONST
#undef EP16_WQE_FIELD
}

template <class L>
__simd_vf__ inline void ep16_select_rdma_vf(__ubuf__ uint32_t* routes, __ubuf__ uint32_t* selected,
                                            __ubuf__ uint32_t* peer_hits, uint32_t first_token,
                                            uint32_t token_count, uint32_t rank, uint32_t peer, uint32_t ratio) {
    constexpr uint32_t kShift = 20U;
    constexpr uint32_t kRecip200 = ((1U << kShift) + 199U) / 200U;
    static_assert(256U * 100U * (200U * kRecip200 - (1U << kShift)) < (1U << kShift));
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0), shift_index;
    vector_uint32_t zero, one, two, wrap, last, carry, token, route_index;
    vector_uint32_t expert, destination, zone, bit, candidate, peer_hit, hit, prefix, previous;
    vector_uint32_t selection, before, global;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(two, 2U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_duplicate_scalar(last, 63U, all);
    asc_duplicate_scalar(carry, 0U, all);
    for (uint32_t base = 0U; base < token_count; base += 64U) {
        asc_add_scalar(token, reinterpret_cast<vector_uint32_t&>(lane), first_token + base, all);
        const auto active = asc_lt_scalar(token, first_token + token_count, all);
        asc_mul_scalar(route_index, token, L::kTopK, all);
        asc_duplicate_scalar(candidate, 0U, all);
        asc_duplicate_scalar(peer_hit, 0U, all);
        for (uint16_t k = 0U; k < L::kTopK; ++k) {
            asc_add_scalar(global, route_index, uint32_t(k), all);
            expert = asc_gather(routes, global, active);
            const auto valid = asc_lt_scalar(expert, L::kNumExperts, active);
            asc_mul_scalar(destination, expert,
                           ((1U << kShift) + L::kExpertsPerRank - 1U) / L::kExpertsPerRank, valid);
            asc_shiftright_scalar(destination, destination, int16_t(kShift), valid);
            asc_and(bit, destination, two, valid);
            asc_shiftright_scalar(zone, destination, int16_t(2), valid);
            const auto other_bit = asc_ne_scalar(bit, rank & 2U, valid);
            const auto other_zone = asc_ne_scalar(zone, rank / 4U, valid);
            const auto remote = asc_and(other_bit, other_zone, all);
            asc_select(hit, one, zero, remote);
            asc_or(candidate, candidate, hit, all);
            const auto matches_peer = asc_eq_scalar(destination, peer, valid);
            asc_select(hit, one, zero, matches_peer);
            asc_or(peer_hit, peer_hit, hit, all);
        }
        prefix = candidate;
        for (uint32_t step = 1U; step < 64U; step <<= 1U) {
            asc_add_scalar(shift_index, lane, int32_t(64U - step), all);
            asc_and(shift_index, shift_index, reinterpret_cast<vector_int32_t&>(wrap), all);
            asc_gather(previous, prefix, reinterpret_cast<vector_uint32_t&>(shift_index));
            const auto has_prev = asc_ge_scalar(lane, int32_t(step), all);
            asc_select(previous, previous, zero, has_prev);
            asc_add(prefix, prefix, previous, all);
        }
        asc_add(prefix, prefix, carry, all);
        asc_gather(carry, prefix, last);
        asc_sub(before, prefix, candidate, all);
        asc_mul_scalar(selection, prefix, ratio * kRecip200, all);
        asc_mul_scalar(before, before, ratio * kRecip200, all);
        asc_shiftright_scalar(selection, selection, int16_t(kShift), all);
        asc_shiftright_scalar(before, before, int16_t(kShift), all);
        asc_sub(before, selection, before, all);
        const auto take = asc_ne_scalar(before, 0U, active);
        asc_select(selection, selection, zero, take);
        asc_scatter(selected, selection, token, active);
        asc_scatter(peer_hits, peer_hit, token, active);
    }
}

template <class L>
__aicore__ inline void ep16_submit_rdma(__gm__ uint8_t* rdma_remote_base, __gm__ uint8_t* rdma_stage_base,
                                        uint32_t stage_block_num, uint64_t peer_mem_bytes, uint32_t rank, uint32_t core,
                                        const typename L::BankLayout& mem, uint32_t task_count, uint32_t group_selected,
                                        __ubuf__ Ep16RdmaSenderUB* rdma_ub, __ubuf__ uint32_t* epoch,
                                        const AscendC::LocalTensor<uint8_t>& rdma_scratch, rdma::QueueContext& queue,
                                        bool& posted) {
    using namespace ep16_hybrid;
    if (!task_count) return;
    const uint32_t peer = Peer(rank, core);
    const uint64_t stage = reinterpret_cast<uint64_t>(rdma_stage_base);
    if (!posted) {
        const uint64_t state = stage + QueueOffset(stage_block_num, core);
        const uint32_t gid = rdma::detail::read_u32(stage + ControlOffset(stage_block_num));
        const auto status = rdma::bind_queue(queue, peer, core + 1U, rdma_stage_base,
            AllocationBytes(stage_block_num), rdma_remote_base, peer_mem_bytes,
            state, state + 64U, gid, kPendingCapacity, 1U);
        EP_DEVICE_ASSERT(status == rdma::Status::success);
        posted = true;
    }
    rdma::detail::DeviceIo io(rdma_scratch);
    auto* wqe_out = reinterpret_cast<__ubuf__ uint32_t*>(rdma_ub->io + 512U);
    // Match the rank bias in peer_buffer_base() and comm::RemoteAddress().
    const uint64_t remote_base = queue.queue.remote_address + static_cast<uint64_t>(peer) * 1024U + mem.recv;
    const uint64_t local_group_base = queue.queue.local_address + PayloadOffset(stage_block_num) +
        static_cast<uint64_t>(core / kPeers) * kMaxSelected * kMaxPacketBytes;
    const uint64_t flags_gm = stage + StageFlagsOffset(stage_block_num) +
        static_cast<uint64_t>(core / kPeers) * kMaxSelected * kStageFlagBytes;
    const uint32_t flags_bytes = group_selected * kStageFlagBytes;

    const uint32_t e0 = epoch[0];
    uint32_t task = 0U;
    while (task < task_count) {
        const uint32_t first_sel0 = rdma_ub->tasks[task] >> 24U;
        for (;;) {
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(rdma_ub->stage_flags),
                                 reinterpret_cast<__gm__ uint8_t*>(flags_gm), 1U, flags_bytes, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NOTALLOC_CLEAN, flags_bytes, flags_bytes);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            const auto* f = rdma_ub->stage_flags[first_sel0];
            if (((f[0] ^ e0) | (f[1] ^ e0) | (f[2] ^ e0) | (f[3] ^ e0) |
                 (f[4] ^ e0) | (f[5] ^ e0) | (f[6] ^ e0) | (f[7] ^ e0)) == 0U) break;
        }
        const uint32_t remain = task_count - task;
        const uint32_t limit = remain < 64U ? remain : 64U;
        uint32_t batch_count = 1U;
        while (batch_count < limit) {
            const uint32_t next_sel0 = rdma_ub->tasks[task + batch_count] >> 24U;
            const auto* nf = rdma_ub->stage_flags[next_sel0];
            if (((nf[0] ^ e0) | (nf[1] ^ e0) | (nf[2] ^ e0) | (nf[3] ^ e0) |
                 (nf[4] ^ e0) | (nf[5] ^ e0) | (nf[6] ^ e0) | (nf[7] ^ e0)) != 0U) break;
            ++batch_count;
        }
        if (queue.state.sq_head - queue.state.sq_completed >= queue.queue.sq_depth - batch_count ||
            queue.state.cq_head - queue.state.cq_completed >= queue.queue.cq_depth ||
            queue.state.cq_head - queue.state.cq_completed >= queue.queue.pending_capacity) {
            EP_DEVICE_ASSERT(rdma::quiet(queue.queue, queue.state, io, 10000000U) == rdma::Status::success);
        }
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        ep16_encode_write_batch_vf(wqe_out, rdma_ub->tasks + task, batch_count,
            queue.state.sq_head, queue.state.wr_head, queue.queue.sq_depth,
            queue.queue.remote_key, queue.queue.local_key, L::kSlotBytes,
            remote_base, local_group_base);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const auto status = rdma::post_send_batch(queue.queue, queue.state, io, 512U, batch_count, batch_count);
        EP_DEVICE_ASSERT(status == rdma::Status::success);
        task += batch_count;
    }
}

template <class L>
__aicore__ inline void ep16_send_packets(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids,
                                         __gm__ uint8_t* input_scales, __gm__ const uint64_t* peer_bases,
                                         __gm__ uint8_t* rdma_remote_base, __gm__ uint8_t* rdma_stage_base,
                                         uint32_t stage_block_num, uint64_t peer_mem_bytes, uint32_t rank,
                                         uint32_t core, const typename L::BankLayout& mem, uint32_t bs,
                                         bool rdma_enabled, __ubuf__ typename L::SenderUB* ub, __ubuf__ uint32_t* epoch,
                                         const AscendC::LocalTensor<uint8_t>& rdma_scratch) {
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
    const bool rdma_active = rdma_enabled && ep16_hybrid::PercentX2(bs) > 0U;
    uint32_t task_count = 0U, group_selected = 0U;
    if (rdma_active) {
        const uint32_t pct = ep16_hybrid::PercentX2(bs);
        const auto grp = ep16_hybrid::Group(bs, core);
        const uint32_t peer = ep16_hybrid::Peer(rank, core);
        auto* peer_hits = ub->state.rdma.stage_counts[0];
        ep16_select_rdma_vf<L>(routes, ub->state.rdma.selected, peer_hits, grp.first, grp.count, rank, peer, pct);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t t = grp.first; t < grp.first + grp.count; ++t) {
            const uint32_t sel = ub->state.rdma.selected[t];
            if (sel) {
                group_selected = sel;
                if (peer_hits[t]) {
                    const uint32_t slot = Wire::get_slot(rank, t);
                    ub->state.rdma.tasks[task_count++] = ((sel - 1U) << 24U) | (slot << 4U) | peer;
                }
            }
        }
        EP_DEVICE_ASSERT(group_selected <= ep16_hybrid::kMaxSelected);
    }
    // Pre-compute expert ordinals in ascending token order so RDMA staging can precede MEM emission.
    uint16_t pre_ordinals[44][8];
    for (uint32_t i = 0U; i < num_tokens; ++i) {
        const uint32_t token = first_token + i;
        for (uint32_t k = 0U; k < 8U; ++k) pre_ordinals[i][k] = Wire::kInvalidExpertOrdinal;
        for (uint32_t k = 0U; k < L::kTopK; ++k) {
            const uint32_t expert = routes[token * L::kTopK + k];
            if (expert < L::kNumExperts) pre_ordinals[i][k] = static_cast<uint16_t>(seen[expert]++);
        }
    }
    if constexpr (L::kInputMode == Ep16InputMode::SharedSmoothInt8) {
        // One shared table per sender core, one quantization per source token.
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->smooth),
                             reinterpret_cast<__gm__ uint8_t*>(input_scales), 1U, L::kHiddenElems * 4U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kHiddenElems * 4U,
                             static_cast<uint32_t>(math::align(L::kHiddenElems * 4U, 32U)));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    const typename L::UBBuffer tokens(ub->tokens[0], 1U, kLocalBatchTokens);
    uint32_t pending_slots = 0U;
    // Initialize each slot once; MTE3 completion protects every later reuse.
    for (uint32_t slot = 0U; slot < num_tokens && slot < kLocalBatchTokens; ++slot)
        ep16_fill_words_vf(
            math::advance_ptr<__ubuf__ uint32_t>(tokens.get_token(slot).get_hidden_ptr(), L::kHiddenBytes), 0U,
            (L::kSlotBytes - L::kHiddenBytes) / 4U);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t next_slot = 0U;

    rdma::QueueContext queue{};
    bool posted = false;
    // Interleave 1 MEM/mirror token per 1 RDMA-selected token during Phase 0 so all 12 Relay cores
    // wake up immediately at token 0 and stay fed in lockstep while RDMA tokens are staged.
    // Once this worker's RDMA tokens are staged, submit all RDMA WRITEs in one batch so NIC runs
    // in parallel with the remaining MEM/mirror tokens.
    const uint32_t token_end = first_token + num_tokens;
    uint32_t rdma_cur = rdma_active ? first_token : token_end;
    uint32_t mem_cur = first_token;
    while (rdma_cur < token_end && ub->state.rdma.selected[rdma_cur] == 0U) ++rdma_cur;
    while (mem_cur < token_end && rdma_active && ub->state.rdma.selected[mem_cur] != 0U) ++mem_cur;
    bool rdma_submitted = !rdma_active;
    bool next_is_mem = true;
    while (rdma_cur < token_end || mem_cur < token_end || !rdma_submitted) {
        if (!rdma_submitted && rdma_cur >= token_end) {
            for (uint32_t slot = 0U; slot < kLocalBatchTokens; ++slot) {
                if (pending_slots & (1U << slot)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
            }
            pending_slots = 0U;
            ep16_submit_rdma<L>(rdma_remote_base, rdma_stage_base, stage_block_num, peer_mem_bytes, rank, core, mem,
                                task_count, group_selected, &ub->state.rdma, epoch, rdma_scratch, queue, posted);
            rdma_submitted = true;
            if (mem_cur >= token_end) break;
        }
        uint32_t token;
        if (!rdma_submitted && rdma_cur < token_end) {
            if (next_is_mem && mem_cur < token_end) {
                token = mem_cur++;
                while (mem_cur < token_end && ub->state.rdma.selected[mem_cur] != 0U) ++mem_cur;
                next_is_mem = false;
            } else {
                token = rdma_cur++;
                while (rdma_cur < token_end && ub->state.rdma.selected[rdma_cur] == 0U) ++rdma_cur;
                next_is_mem = true;
            }
        } else {
            token = mem_cur++;
            while (mem_cur < token_end && rdma_active && ub->state.rdma.selected[mem_cur] != 0U) ++mem_cur;
        }
        const uint32_t sel = rdma_active ? ub->state.rdma.selected[token] : 0U;
            const uint32_t local_idx = token - first_token;
            uint32_t header[L::kTopK + 1U], direct[L::kTopK], direct_count = 0U, duplicate_cards = 0U;
            uint32_t trailer_experts[8];
            for (uint32_t k = 0U; k < 8U; ++k) trailer_experts[k] = Wire::kInvalidExpertId;
            for (uint32_t i = 0U; i <= L::kTopK; ++i) header[i] = 0U;
            uint32_t destinations = 0U;
            for (uint32_t k = 0U; k < L::kTopK; ++k) {
                const uint32_t expert = routes[token * L::kTopK + k];
                if (expert >= L::kNumExperts) continue;
                trailer_experts[k] = expert;
                const uint32_t dest = expert / L::kExpertsPerRank, bit = 1U << dest;
                if (destinations & bit) {
                    duplicate_cards |= bit;
                    continue;
                }
                destinations |= bit;
                const uint32_t descriptor = Wire::get_descriptor(dest, rank, token);
                if (Wire::is_two_hop(rank, dest)) {
                    if (!sel) header[1U + header[0]++] = descriptor;
                } else {
                    direct[direct_count++] = descriptor;
                }
            }
            if (!sel && !header[0] && !direct_count) continue;
            const uint32_t slot = next_slot++ % kLocalBatchTokens;
            const auto packet = tokens.get_token(slot);
            if (pending_slots & (1U << slot)) {
                asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
                pending_slots &= ~(1U << slot);
            }
            {
                auto* tail = packet.template get_header_ptr<__ubuf__ uint32_t>();
                for (uint32_t word = 0U; word <= L::kTopK; ++word) tail[word] = header[word];
                auto* ordinals = packet.template get_expert_ordinals_ptr<__ubuf__ uint32_t>();
                for (uint32_t p = 0U; p < 4U; ++p)
                    ordinals[p] = static_cast<uint32_t>(pre_ordinals[local_idx][p * 2U]) |
                                  (static_cast<uint32_t>(pre_ordinals[local_idx][p * 2U + 1U]) << 16U);
            }
            {
                auto* trailer_words = packet.template get_identity_ptr<__ubuf__ uint32_t>();
                trailer_words[0U] = token;
                for (uint32_t p = 0U; p < Wire::kIdentityExpertWords; ++p) {
                    const uint32_t hi = p * 2U + 1U < L::kTopK ? trailer_experts[p * 2U + 1U] : Wire::kInvalidExpertId;
                    trailer_words[p + 1U] = trailer_experts[p * 2U] | (hi << 16U);
                }
                trailer_words[Wire::kIdentitySourceWord] = rank;
                trailer_words[Wire::kIdentityVersionWord] = Wire::kIdentityVersion;
                trailer_words[Wire::kIdentityDuplicateCardsWord] = duplicate_cards;
            }
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            if constexpr (L::kInputMode == Ep16InputMode::SharedSmoothInt8) {
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
                asc_copy_gm2ub_align(
                    reinterpret_cast<__ubuf__ uint8_t*>(ub->input),
                    math::advance_ptr<__gm__ uint8_t>(x, static_cast<uint64_t>(token) * L::kHiddenElems * 2U), 1U,
                    L::kHiddenElems * 2U, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    L::kHiddenElems * 2U, static_cast<uint32_t>(math::align(L::kHiddenElems * 2U, 32U)));
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                auto* products = ub->products;
                auto* scalar = ub->scalar;
                auto* quantized = packet.template get_hidden_ptr<__ubuf__ int8_t>();
                ep16_compute_products_vf(scalar, products, reinterpret_cast<__ubuf__ bfloat16_t*>(ub->input), ub->smooth,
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
                *packet.template get_scales_ptr<__ubuf__ float>() = dequant;
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            } else {
                ep16_read_local_field(
                    math::advance_ptr<__gm__ uint8_t>(x, static_cast<uint64_t>(token) * L::kHiddenBytes),
                    packet.get_hidden_ptr(), L::kHiddenBytes);
                if constexpr (L::kScaleBytes > 0U)
                    ep16_read_local_field(
                        math::advance_ptr<__gm__ uint8_t>(input_scales, static_cast<uint64_t>(token) * L::kScaleBytes),
                        packet.get_scales_ptr(), L::kScaleBytes);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            if (sel) {
                const uint64_t stage_off = ep16_hybrid::PayloadSlot(stage_block_num, core, sel);
                const uint64_t flag_off = ep16_hybrid::StageFlagSlot(stage_block_num, core, sel);
                asc_copy_ub2gm_align(rdma_stage_base + stage_off, packet.get_base_ptr(), 1U, L::kLocalSlotBytes,
                                     asc_store_l2_cache_mode::NOTALLOC_CLEAN, L::kLocalSlotBytes, L::kLocalSlotBytes);
                asc_copy_ub2gm_align(rdma_stage_base + flag_off, reinterpret_cast<__ubuf__ uint8_t*>(epoch), 1U,
                                     ep16_hybrid::kStageFlagBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                                     ep16_hybrid::kStageFlagBytes, ep16_hybrid::kStageFlagBytes);
            }
            if (header[0]) {
                const auto output =
                    mem.get_mirror_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_bases[paired])).get_token(token);
                asc_copy_ub2gm_align(output.get_base_ptr(), packet.get_base_ptr(), 1U, L::kLocalSlotBytes,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kLocalSlotBytes,
                                     static_cast<uint32_t>(math::align(L::kLocalSlotBytes, 32U)));
            }
            for (uint32_t k = 0U; k < direct_count; ++k) {
                const uint32_t descriptor = direct[k];
                const auto output = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_bases[descriptor & 15U]))
                                        .get_token(descriptor >> 4U);
                asc_copy_ub2gm_align(output.get_base_ptr(), packet.get_base_ptr(), 1U, L::kLocalSlotBytes,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kLocalSlotBytes,
                                     static_cast<uint32_t>(math::align(L::kLocalSlotBytes, 32U)));
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
            pending_slots |= 1U << slot;
    }
    for (uint32_t slot = 0U; slot < kLocalBatchTokens; ++slot)
        if (pending_slots & (1U << slot)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
    if (posted) EP_DEVICE_ASSERT(rdma::quiet(queue, rdma_scratch) == rdma::Status::success);
}

template <class L>
__aicore__ inline void ep16_relay_packets(__gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t core,
                                          const typename L::BankLayout& mem, uint32_t,
                                          __ubuf__ typename L::SenderUB* ub, __ubuf__ uint32_t* epoch) {
    using Wire = typename L::Wire;
    const uint32_t relay_core = core - kSenderCount;
    const uint64_t local = peer_bases[rank];
    auto* count_frame =
        mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(local), rank ^ kRelayPairedRankBit);
    const auto mirror_buffer = mem.get_mirror_buffer(reinterpret_cast<__gm__ uint8_t*>(local));
    // Count production has drained its IO before the workspace union becomes
    // relay storage. Relays can now progress alongside the source senders.
    while (!ep16_try_count_flags(count_frame, 1U, &ub->state.poll.count, epoch)) {
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->state.mirror_bitmap),
                         math::advance_ptr<__gm__ uint8_t>(count_frame, Wire::kMirrorBitmapOffset), 1U,
                         Wire::kMirrorBitmapBytes, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, Wire::kMirrorBitmapBytes,
                         static_cast<uint32_t>(math::align(Wire::kMirrorBitmapBytes, 32U)));
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->state.seen),
                         math::advance_ptr<__gm__ uint8_t>(count_frame, offsetof(Ep16CountFrame, card_tokens)),
                         1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const uint32_t paired_bs = ub->state.seen[1];
    const uint32_t each = paired_bs / kRelayCount, extra = paired_bs % kRelayCount;
    const uint32_t first_token = relay_core * each + math::min(relay_core, extra);
    const uint32_t num_tokens = each + static_cast<uint32_t>(relay_core < extra);
    if (!num_tokens) return;
    const typename L::UBBuffer tokens(ub->tokens[0], 1U, kLocalBatchTokens);
    uint32_t pending_slots = 0U, next_slot = 0U;
    auto* bitmap = ub->state.mirror_bitmap;
    auto* reset = reinterpret_cast<__ubuf__ uint8_t*>(ub->state.reset_pattern);
    ep16_fill_words_vf(ub->state.reset_pattern[0], kEp16TokenSentinel, L::kTokenProbeCount * 8U);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (uint32_t token = first_token; token < first_token + num_tokens; ++token) {
        if (!(bitmap[token / 32U] & (1U << (token % 32U)))) continue;
        const auto mirror = mirror_buffer.get_token(token);
        auto* scratch = &ub->state.poll.token;
        const typename L::UBSample sample(scratch->sample);
        // Retire Scalar's previous snapshot before MTE2 reuses the sample.
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
        for (;;) {
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            ep16_sample_token_probes<L>(mirror, sample);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            ep16_count_unready_probes_vf(scratch->result, sample.template get_base_ptr<__ubuf__ uint32_t>(), 1U,
                                         L::kTokenProbeCount, L::kTokenSampleBytes / 4U);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            if (scratch->result[0] == 0U) break;
        }
        auto* header = sample.template get_header_ptr<__ubuf__ uint32_t>();
        const uint32_t relay = header[0];
        uint32_t descriptors[L::kTopK];
#pragma unroll
        for (uint32_t k = 0U; k < L::kTopK; ++k) descriptors[k] = header[1U + k];
        const uint32_t slot = next_slot++ % kLocalBatchTokens;
        const auto packet = tokens.get_token(slot);
        if (pending_slots & (1U << slot)) {
            asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
            pending_slots &= ~(1U << slot);
        }
        asc_copy_gm2ub_align(packet.get_base_ptr(), mirror.get_base_ptr(), 1U, L::kLocalSlotBytes, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kLocalSlotBytes,
                             static_cast<uint32_t>(math::align(L::kLocalSlotBytes, 32U)));
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
        // This segment is the mirror slot's only reader. Once its packet is in
        // UB, queue the reset while Scalar decodes the relay header; later
        // forwarding and reset share the slot's final MTE3 completion event.
        asc_copy_ub2gm_align(mirror.get_base_ptr(), reset, L::kTokenProbeCount, 32U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, 32U);
        // Scalar uses the already-ready header snapshot; the packet load only
        // feeds MTE3 and does not add a wait on the instruction-issue pipeline.
        for (uint32_t k = 0U; k < relay; ++k) {
            const uint32_t descriptor = descriptors[k];
            const auto output = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_bases[descriptor & 15U]))
                                    .get_token(descriptor >> 4U);
            asc_copy_ub2gm_align(output.get_base_ptr(), packet.get_base_ptr(), 1U, L::kLocalSlotBytes,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kLocalSlotBytes,
                                 static_cast<uint32_t>(math::align(L::kLocalSlotBytes, 32U)));
        }
        asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
        pending_slots |= 1U << slot;
    }
    for (uint32_t slot = 0U; slot < kLocalBatchTokens; ++slot)
        if (pending_slots & (1U << slot)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(slot));
}

template <class L>
__simd_vf__ inline void ep16_build_expert_prefixes_vf(__ubuf__ uint32_t* input, __ubuf__ uint32_t* output) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0), shift_index, zero_index;
    vector_uint32_t position, source, expert, index, count, scan, shifted, sum, broadcast, carry, wrap, zero,
        source_bits;
    asc_duplicate_scalar(carry, 0U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(zero_index, 0, all);
    asc_duplicate_scalar(source_bits, 15U, all);
    for (uint16_t batch = 0U; batch < (L::kNumExperts + 63U) / 64U; ++batch) {
        asc_add_scalar(position, reinterpret_cast<vector_uint32_t&>(lane), batch * 64U, all);
        asc_and(source, position, source_bits, all);
        asc_shiftright_scalar(expert, position, int16_t(4), all);
        asc_shiftleft_scalar(index, source, int16_t(7), all);
        asc_add(index, index, expert, all);
        const auto active = asc_lt_scalar(position, L::kNumExperts, all);
        count = asc_gather(input, index, all);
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
__simd_vf__ inline void ep16_build_source_prefix_vf(__ubuf__ uint32_t* frames, __ubuf__ uint32_t* output) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t ranks = kRanks;
    const auto active = asc_update_mask_b32(ranks);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, values, zero;
    asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), sizeof(Ep16CountFrame) / 4U, all);
    asc_add_scalar(index, index, offsetof(Ep16CountFrame, card_tokens) / 4U, all);
    values = asc_gather(frames, index, active);
    asc_duplicate_scalar(zero, 0U, all);
    asc_select(values, values, zero, active);
    ep16_prefix_sum_regs(values);
    asc_storealign(output, values, all);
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
__simd_vf__ inline void ep16_expand_batch_vf(__ubuf__ uint8_t* samples, __ubuf__ uint32_t* prefix,
                                             __ubuf__ uint32_t* ready,
                                             __ubuf__ uint32_t* rows, __ubuf__ typename L::RowMetaUB* meta,
                                             uint32_t count, uint32_t rank, bool unique) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    uint32_t words = count * L::kTopK;
    const auto active = asc_update_mask_b32(words);
    vector_uint32_t batch_token, token_base, sample_base, k;
    asc_mul_scalar(batch_token, reinterpret_cast<vector_uint32_t&>(lane),
                   ((1U << 20U) + L::kTopK - 1U) / L::kTopK, all);
    asc_shiftright_scalar(batch_token, batch_token, int16_t(20), all);
    asc_mul_scalar(token_base, batch_token, L::kTopK, all);
    asc_sub(k, reinterpret_cast<vector_uint32_t&>(lane), token_base, all);
    asc_mul_scalar(sample_base, batch_token, 8U, all);
    asc_add_scalar(sample_base, sample_base, 1U, all);
    sample_base = asc_gather(ready, sample_base, active);
    asc_mul_scalar(sample_base, sample_base, L::kSampleStride / 4U, all);
    vector_uint32_t word, shift, route, local, card, index, zero, one, low, invalid, current, row,
        source, expert_ordinal, token;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(low, 0xFFFFU, all);
    asc_duplicate_scalar(invalid, UINT32_MAX, all);
    asc_shiftright_scalar(word, k, int16_t(1), all);
    asc_add_scalar(word, word, 1U, all);
    asc_add(word, word, sample_base, all);
    auto* trailer = reinterpret_cast<__ubuf__ uint32_t*>(
        samples + L::kSampledMetadataOffset + L::Wire::kIdentityTrailerPhysical - L::kPacket.header_offset);
    route = asc_gather(trailer, word, active);
    asc_and(shift, k, one, all);
    asc_shiftleft_scalar(shift, shift, int16_t(4), all);
    asc_shiftright(route, route, reinterpret_cast<vector_int32_t&>(shift), all);
    asc_and(route, route, low, all);
    asc_add_scalar(index, sample_base, L::Wire::kIdentitySourceWord, all);
    source = asc_gather(trailer, index, active);
    asc_shiftright_scalar(word, k, int16_t(1), all);
    asc_add(word, word, sample_base, all);
    auto* ordinals = reinterpret_cast<__ubuf__ uint32_t*>(
        samples + L::kSampledMetadataOffset + L::Wire::kExpertOrdinalPhysical - L::kPacket.header_offset);
    expert_ordinal = asc_gather(ordinals, word, active);
    asc_shiftright(expert_ordinal, expert_ordinal, reinterpret_cast<vector_int32_t&>(shift), all);
    asc_and(expert_ordinal, expert_ordinal, low, all);
    const auto valid = asc_lt_scalar(route, L::kNumExperts, active);
    asc_mul_scalar(card, route, ((1U << 20U) + L::kExpertsPerRank - 1U) / L::kExpertsPerRank, all);
    asc_shiftright_scalar(card, card, int16_t(20), all);
    const auto here = asc_eq_scalar(card, rank, valid);
    asc_add_scalar(local, route, 0U - rank * L::kExpertsPerRank, all);
    asc_mul_scalar(index, local, kRanks, all);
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
        // The single writer per token publishes its row and TopK index.
        asc_mul_scalar(index, batch_token, 8U, all);
        asc_scatter(rows, row, index, here);
        asc_scatter(rows + 1U, k, index, here);
    } else {
        // Sender ordinals already disambiguate repeated expert IDs.
        asc_select(row, row, invalid, here);
        asc_mul_scalar(index, batch_token, 8U, all);
        asc_add(index, index, k, all);
        asc_scatter(rows, row, index, active);
    }

    token = asc_gather(trailer, sample_base, active);
    constexpr uint32_t stride = sizeof(typename L::RowMetaUB) / 4U;
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(meta);
    asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), stride, all);
    asc_scatter(output, source, index, here);
    asc_scatter(output + 1U, token, index, here);
    asc_scatter(output + 2U, k, index, here);
}

template <class L>
__aicore__ inline uint32_t ep16_read_metadata_batch(typename L::GMBuffer recv,
                                                     __ubuf__ typename L::ReceiverUB* ub, uint32_t first,
                                                     uint32_t count, uint32_t& deferred, bool& unique, uint32_t rank) {
    uint32_t slots[kReceiverSlots];
    for (uint32_t i = 0U; i < count; ++i) slots[i] = ub->pending[first + i];
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID7);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
    for (uint32_t i = 0U; i < count; ++i) {
        const typename L::UBSample sample(ub->samples[i]);
        ep16_sample_token_probes<L>(recv.get_token(slots[i]), sample);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
    ep16_count_unready_probes_vf(ub->probe_results[0],
        reinterpret_cast<__ubuf__ uint32_t*>(ub->samples), count, L::kTokenProbeCount, L::kSampleStride / 4U);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t ready = 0U, duplicate_cards = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        if (ub->probe_results[i][0]) {
            // All input slots have been read; compaction never overtakes the next batch.
            ub->pending[deferred++] = slots[i];
            continue;
        }
        ub->ready[ready][0] = slots[i];
        ub->ready[ready++][1] = i;
        const typename L::UBSample sample(ub->samples[i]);
        duplicate_cards |= sample.template get_identity_ptr<__ubuf__ uint32_t>()[L::Wire::kIdentityDuplicateCardsWord];
    }
    unique = (duplicate_cards & (1U << rank)) == 0U;
    return ready;
}

template <class L>
__aicore__ inline void ep16_receive_packets(__gm__ uint8_t* expand_x, __gm__ uint8_t* dynamic_scales,
                                            __gm__ uint8_t* expert_token_nums, __gm__ uint8_t* send_counts,
                                            __gm__ uint8_t* destination_index, uint64_t local, uint32_t rank,
                                            uint32_t core, const typename L::BankLayout& mem, uint32_t bs,
                                            __ubuf__ typename L::ReceiverUB* ub, __ubuf__ uint32_t* epoch) {
    auto* frames = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(local));
    auto* scratch = &ub->control.count;
    // All count frames are consumed before the staging union becomes payload storage.
    for (;;) {
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(scratch->flags),
                             reinterpret_cast<__gm__ uint8_t*>(frames->epoch), 16U, 32U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(Ep16CountFrame), 32U);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        ep16_count_epoch_vf(scratch->result, scratch->flags[0], epoch, 1U, 128U, 128U);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        if (scratch->result[0] == 128U) break;
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->staging.received_counts),
                         reinterpret_cast<__gm__ uint8_t*>(frames), 1U, 8192U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 8192U, 8192U);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    ep16_build_expert_prefixes_vf<L>(reinterpret_cast<__ubuf__ uint32_t*>(ub->staging.received_counts), ub->prefix);
    ep16_build_source_prefix_vf(reinterpret_cast<__ubuf__ uint32_t*>(ub->staging.received_counts),
                                ub->source_prefix);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    auto* prefix = ub->prefix;
    const uint32_t receiver = core - kReceiverBegin;
    const uint32_t total = ub->source_prefix[kRanks - 1U];
    const uint32_t first_task = total * receiver / kReceiverCount;
    const uint32_t end_task = total * (receiver + 1U) / kReceiverCount;
    uint32_t num_pending = end_task - first_task, output_first = 0U, source_begin = 0U;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    for (uint32_t source = 0U; source < kRanks; ++source) {
        const uint32_t source_end = ub->source_prefix[source];
        const uint32_t overlap_begin = math::max(first_task, source_begin);
        const uint32_t overlap_end = math::min(end_task, source_end);
        if (overlap_begin < overlap_end) {
            const uint32_t source_bs = ub->staging.received_counts[source].card_tokens[1];
            ep16_build_pending_slots_vf<L>(ub->staging.received_counts[source].card_bitmap, ub->pending,
                source_bs, source, overlap_begin - source_begin, overlap_end - source_begin, output_first);
            output_first += overlap_end - overlap_begin;
        }
        source_begin = source_end;
    }
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if (core == kReceiverBegin) {
        auto* totals = ub->totals;
        uint32_t previous = 0U;
        for (uint32_t e = 0U; e < L::kExpertsPerRank; ++e) {
            const uint32_t inclusive = prefix[e * 16U + 15U];
            totals[e] = int64_t(inclusive - previous);
            previous = inclusive;
        }
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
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
    if (!num_pending) return;
    const auto recv = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(local));
    ep16_fill_words_vf(ub->control.reset_pattern[0], kEp16TokenSentinel, L::kTokenProbeCount * 8U);
    uint32_t pending_banks = 0U, next_bank = 0U;
    while (num_pending) {
        uint32_t deferred = 0U;
        for (uint32_t first = 0U; first < num_pending; first += kReceiverSlots) {
            const uint32_t sampled = math::min(num_pending - first, kReceiverSlots);
            bool unique;
            const uint32_t count = ep16_read_metadata_batch<L>(recv, ub, first, sampled, deferred, unique, rank);
            if (!count) continue;
            const uint32_t bank = next_bank++ % kReceiverBanks;
            const uint32_t base = bank * kReceiverSlots;
            // Reuse only the retired bank; the other bank may still be writing
            // its output while this batch loads payload and expands metadata.
            if (pending_banks & (1U << bank))
                asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(bank));
            pending_banks &= ~(1U << bank);
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            // Queue every payload read before Vector constructs the batch's rows.
            for (uint32_t slot = 0U; slot < count; ++slot) {
                const typename L::UBToken token(ub->staging.tokens[base + slot]);
                constexpr uint32_t bytes = L::kTokenPayloadReadBytes;
                constexpr uint32_t padded_bytes = static_cast<uint32_t>(Align(bytes, 32U));
                constexpr uint8_t padding = static_cast<uint8_t>(padded_bytes - bytes);
                asc_copy_gm2ub_align(token.get_base_ptr(), recv.get_token(ub->ready[slot][0]).get_base_ptr(),
                                     1U, bytes, 0U, padding, padding != 0U,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, padded_bytes);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
            ep16_expand_batch_vf<L>(ub->samples[0], prefix, ub->ready[0], ub->row_keys[base], ub->row_meta[base],
                                    count, rank, unique);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
            for (uint32_t slot = 0U; slot < count; ++slot) {
                const typename L::UBToken token(ub->staging.tokens[base + slot]);
                for (uint32_t i = 0U; i < (unique ? 1U : L::kTopK); ++i) {
                    const uint32_t k = unique ? ub->row_keys[base + slot][1] : i;
                    const uint32_t row = ub->row_keys[base + slot][unique ? 0U : k];
                    if (row == UINT32_MAX) continue;
                    auto* meta = &ub->row_meta[base + slot][k];
                    asc_copy_ub2gm_align(
                        math::advance_ptr<__gm__ uint8_t>(expand_x, static_cast<uint64_t>(row) * L::kHiddenBytes),
                        token.get_hidden_ptr(), 1U, L::kHiddenBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        L::kHiddenBytes, static_cast<uint32_t>(Align(L::kHiddenBytes, 32U)));
                    if constexpr (L::kScaleBytes > 0U)
                        asc_copy_ub2gm_align(math::advance_ptr<__gm__ uint8_t>(
                                                 dynamic_scales, static_cast<uint64_t>(row) * L::kScaleBytes),
                                             token.get_scales_ptr(), 1U, L::kScaleBytes,
                                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kScaleBytes,
                                             static_cast<uint32_t>(Align(L::kScaleBytes, 32U)));
                    asc_copy_ub2gm_align(
                        math::advance_ptr<__gm__ uint8_t>(destination_index, static_cast<uint64_t>(row) * 12U),
                        reinterpret_cast<__ubuf__ uint8_t*>(meta->destination), 1U, 12U,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 12U, 32U);
                }
                // Only this ready token is consumed; deferred slots retain their probes.
                asc_copy_ub2gm_align(recv.get_token(ub->ready[slot][0]).get_base_ptr(),
                    reinterpret_cast<__ubuf__ uint8_t*>(ub->control.reset_pattern), L::kTokenProbeCount, 32U,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 512U, 32U);
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(bank));
            pending_banks |= 1U << bank;
        }
        num_pending = deferred;
    }
    for (uint32_t bank = 0U; bank < kReceiverBanks; ++bank)
        if (pending_banks & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(bank));
}

template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenBytes, uint32_t kNumTopk,
          uint32_t kNumExperts, uint32_t kNumVecCores, uint32_t kNumUbBytes, bool kPrequantized, bool kSmoothInt8>
__aicore__ inline void run_ep16_dispatch(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
                                         __gm__ uint8_t* expand_x_out, __gm__ uint8_t* dynamic_scales_out,
                                         __gm__ uint8_t* expert_token_nums_out, __gm__ uint8_t* send_counts_out,
                                         __gm__ uint8_t* destination_index_out, __gm__ uint8_t* pair8_plan_out,
                                         __gm__ uint8_t* input_scales,
                                         __gm__ uint8_t* peer_ptrs, __gm__ uint8_t* rdma_remote_base,
                                         __gm__ uint8_t* rdma_stage_base, uint32_t rank, uint32_t num_tokens,
                                         uint32_t stage_block_num, uint64_t peer_mem_bytes, uint32_t core_idx) {
    static_assert(kNumRanks == kRanks && kNumVecCores == kCores && (kPrequantized || kSmoothInt8),
                  "EP16 Group4 requires FP8 or shared Smooth INT8");
    static_assert(!(kPrequantized && kSmoothInt8), "Smooth INT8 requires BF16 input");
    constexpr uint32_t kNumHiddenElems = kPrequantized ? kNumHiddenBytes : kNumHiddenBytes / sizeof(bfloat16_t);
    constexpr Ep16InputMode kInputMode = kSmoothInt8 ? Ep16InputMode::SharedSmoothInt8 : Ep16InputMode::Fp8;
    using L = Ep16Layout<kNumHiddenElems, kNumMaxTokensPerRank, kNumExperts, kNumTopk, kInputMode>;
    static_assert(sizeof(typename L::UBLayout) <= kNumUbBytes, "EP16 UB capacity");

    const auto* peer_bases = reinterpret_cast<__gm__ const uint64_t*>(peer_ptrs);
    const uint64_t local = peer_bases[rank];
    const bool rdma_enabled =
        rdma_stage_base != nullptr && rdma_remote_base != nullptr && stage_block_num >= ep16_hybrid::kWorkers;

    const uint32_t magic = RotateDispatchServerDedupMagic(reinterpret_cast<__gm__ uint8_t*>(local), core_idx);
    const uint64_t window_offset = DispatchServerDedupWindowOffset(int64_t(magic));
    const auto& mem = L::kBanks[window_offset / kWindowBytes];
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, sizeof(typename L::UBLayout));
    const auto storage = buffer.Get<uint8_t>();
    auto* ub = reinterpret_cast<__ubuf__ typename L::UBLayout*>(storage.GetPhyAddr());
    auto* epoch = ub->epoch.values;
    const uint64_t epoch_address = local + core_idx * 512U + kEpochOffset;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->epoch.input),
                         reinterpret_cast<__gm__ uint8_t*>(epoch_address), 1U, 32U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
    ep16_prepare_epoch_vf(epoch, ub->epoch.input);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if (is_sender(core_idx)) {
        constexpr uint32_t kRdmaIoOffset =
            offsetof(typename L::UBLayout, workspace) + offsetof(typename L::SenderUB, state) +
            offsetof(typename L::SenderStateUB, rdma) + offsetof(Ep16RdmaSenderUB, io);
        const auto rdma_scratch = storage[kRdmaIoOffset];
        ep16_send_packets<L>(x, expert_ids, input_scales, peer_bases, rdma_remote_base, rdma_stage_base,
                             stage_block_num, peer_mem_bytes, rank, core_idx, mem, num_tokens, rdma_enabled,
                             &ub->workspace.sender, epoch, rdma_scratch);
    } else {
        if (core_idx < kCountProducerEnd) {
            ep16_publish_counts<L>(expert_ids, expert_scales, pair8_plan_out,
                                   peer_bases, rank, core_idx, mem, num_tokens, rdma_enabled,
                                   &ub->workspace.receiver.staging.counts, epoch);
        } else if (core_idx < kCountRelayEnd) {
            ep16_forward_counts<L>(peer_bases, local, rank, core_idx, mem, &ub->workspace.receiver, epoch);
        }
        if (core_idx < kReceiverBegin) {
            ep16_relay_packets<L>(peer_bases, rank, core_idx, mem, num_tokens, &ub->workspace.sender, epoch);
        } else {
            ep16_receive_packets<L>(expand_x_out, dynamic_scales_out, expert_token_nums_out, send_counts_out,
                                    destination_index_out, local, rank, core_idx,
                                    mem, num_tokens, &ub->workspace.receiver, epoch);
        }
        if (core_idx < kCountProducerEnd) {
            auto* receiver = &ub->workspace.receiver;
            Ep16CollectPairPlans<L>(pair8_plan_out, local, rank, mem, core_idx - kSenderCount, num_tokens, epoch[0],
                                    reinterpret_cast<__ubuf__ uint8_t*>(&receiver->staging.counts.frame),
                                    &receiver->control.count, epoch);
        }
    }
    // Persist only this core's count epoch after draining its IO.
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(epoch_address), reinterpret_cast<__ubuf__ uint8_t*>(epoch),
                         1U, 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

}  // namespace deep_ep
