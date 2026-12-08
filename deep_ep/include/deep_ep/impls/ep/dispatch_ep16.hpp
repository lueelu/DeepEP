// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// EP16 dispatch protocol: static UB layout, count forwarding, payload transport, and metadata publication.
#pragma once

#include <cstdint>

#include <c_api/asc_memory_vector.h>
#include <c_api/asc_simd.h>
#include <c_api/spr/spr.h>
#include <c_api/sys_var/sys_var.h>
#include <kernel_operator.h>

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>

namespace deep_ep {

// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// Local DMA dependencies and epoch lifetime use fixed C-API events and static UB.
__simd_vf__ inline void Ep16FillWordsVF(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words)
{
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

__simd_vf__ inline void Ep16EpochPrepareVF(__ubuf__ uint32_t* output, __ubuf__ uint32_t* input)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t source, value, zero;
    vector_int32_t index;
    asc_loadalign(source, input);
    asc_duplicate_scalar(index, 0, all);
    asc_gather(value, source, reinterpret_cast<vector_uint32_t&>(index));
    asc_add_scalar(value, value, 1U, all);
    const auto wrapped = asc_eq_scalar(value, 0U, all);
    asc_duplicate_scalar_merge(value, 1U, wrapped);
    asc_storealign(output, value, all);
}

__simd_vf__ inline void Ep16EpochCopyVF(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* epoch, uint32_t words)
{
    vector_uint32_t values;
    asc_loadalign(values, epoch);
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

__simd_vf__ inline void Ep16EpochCountVF(__ubuf__ uint32_t* output, __ubuf__ uint32_t* flags,
                                     __ubuf__ uint32_t* epoch, uint32_t rows,
                                     uint32_t wordsPerRow, uint32_t strideWords)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    vector_uint32_t expected;
    asc_loadalign(expected, epoch);
    for (uint32_t row = 0U; row < rows; ++row) {
        vector_uint32_t total;
        asc_duplicate_scalar(total, 0U, all);
        for (uint32_t offset = 0U, remaining = wordsPerRow; offset < wordsPerRow; offset += 64U) {
            const auto active = asc_update_mask_b32(remaining);
            vector_uint32_t values, matches;
            asc_loadalign(values, flags + row * strideWords + offset);
            const auto equal = asc_eq(reinterpret_cast<vector_int32_t&>(values),
                                      reinterpret_cast<vector_int32_t&>(expected), active);
            asc_duplicate_scalar(matches, 0U, all);
            asc_duplicate_scalar_merge(matches, 1U, equal);
            asc_add(total, total, matches, all);
        }
        vector_uint32_t reduced;
        asc_reduce_sum(reduced, total, all);
        asc_storealign(output + row * 8U, reduced, one);
    }
}

constexpr uint32_t kEp16VectorEpochBytes = 288U;
class Ep16VectorEpoch {
public:
    __aicore__ inline explicit Ep16VectorEpoch(__ubuf__ uint8_t* storage) : w_(storage) {}

    __aicore__ inline void Begin(uint64_t address)
    {
        asc_copy_gm2ub_align(w_, reinterpret_cast<__gm__ uint8_t*>(address), 1U, 32U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (32U) + (0U), uint32_t(math::align((32U) + (0U), 32U)) + (0U));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
    }

    __aicore__ inline void Ep16Prepare()
    {
        if (prepared_) return;
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
        Ep16EpochPrepareVF(Values(), reinterpret_cast<__ubuf__ uint32_t*>(w_));
        prepared_ = true;
    }

    __aicore__ inline void Copy(__ubuf__ uint32_t* dst, uint32_t words)
    {
        Ep16Prepare();
        Ep16EpochCopyVF(dst, Values(), words);
    }

    __aicore__ inline void Count(__ubuf__ uint32_t* output, __ubuf__ uint32_t* flags,
                                 uint32_t rows, uint32_t wordsPerRow, uint32_t strideWords)
    {
        Ep16Prepare();
        Ep16EpochCountVF(output, flags, Values(), rows, wordsPerRow, strideWords);
    }

    __aicore__ inline void Join()
    {
        Ep16Prepare();
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID7); asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID7);
    }

    __aicore__ inline __ubuf__ uint32_t* Values() const
    {
        return reinterpret_cast<__ubuf__ uint32_t*>(w_ + 32U);
    }

    __aicore__ inline void ReleaseInput() {}
    __aicore__ inline void ReleaseJoin() {}

private:
    __ubuf__ uint8_t* w_;
    bool prepared_ = false;
};

// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// Group4 transport publishes the latest legacy PUT1 metadata.
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define EP16_META_INLINE __aicore__ inline
#else
#define EP16_META_INLINE inline
#endif

template <class Layout>
struct Ep16RowPlan {
    uint32_t mask = 0U, owner = Layout::kTopK, reducer = kRanks;
};

template <class L>
EP16_META_INLINE void Ep16IncludeRow(Ep16RowPlan<L>& p, uint32_t k, uint32_t rank)
{
    p.mask |= 1U << k;
    if (p.owner == L::kTopK) {
        p.owner = k;
        p.reducer = rank;
    }
}

template <class L>
EP16_META_INLINE Ep16RowPlan<L> Ep16PlanGroup(uint32_t source, const uint32_t* expert, uint32_t group, bool dedup)
{
    Ep16RowPlan<L> p;
    for (uint32_t k = 0U; k < L::kTopK; ++k)
        if (expert[k] < L::kNumExperts && (expert[k] / L::kExpertsPerRank >> 2U) == group)
            Ep16IncludeRow<L>(p, k, expert[k] / L::kExpertsPerRank);
    if (!dedup || group == (source >> 2U) || !(p.mask & (p.mask - 1U))) {
        p.owner = L::kTopK;
        p.reducer = kRanks;
    }
    return p;
}
struct Ep16SourcePlan {
    uint32_t mask = 0U, partial = 0U;
};

template <class L>
EP16_META_INLINE Ep16SourcePlan Ep16PlanSource(uint32_t source, const uint32_t* expert, bool dedup)
{
    Ep16SourcePlan p;
    for (uint32_t group = 0U; group < 4U; ++group) {
        const Ep16RowPlan<L> row = Ep16PlanGroup<L>(source, expert, group, dedup);
        if (row.owner == L::kTopK) p.mask |= row.mask;
        else {
            p.mask |= 1U << row.owner;
            p.partial |= 1U << row.owner;
        }
    }
    return p;
}
constexpr uint32_t kEp16UnitWeightBits = 0x3F800000U;
EP16_META_INLINE uint32_t Ep16SourceWeightBits(const Ep16SourcePlan& p, uint32_t k, uint32_t original)
{
    return p.partial & (1U << k) ? kEp16UnitWeightBits : original;
}

template <class L>
EP16_META_INLINE bool Ep16SupportsCombine(const uint32_t* experts, bool dedup)
{
    for (uint32_t k = 0U; k < L::kTopK; ++k) {
        if (experts[k] >= L::kNumExperts) continue;
        for (uint32_t j = 0U; j < k; ++j)
            if (experts[j] == experts[k]) return false;
    }
    return true;
}


#undef EP16_META_INLINE

// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// Count publication, forwarding and epoch polling use C-API DMA and standalone VF helpers.
// Vector readers use 64 route lanes. Pad only UB, never the caller's GM.
template <class L>
__aicore__ inline void Ep16ReadRoutes(uint64_t address, __ubuf__ uint8_t* w, uint32_t bs)
{
    if ((bs * L::kTopK) % 64U) {
        Ep16FillWordsVF(reinterpret_cast<__ubuf__ uint32_t*>(w), UINT32_MAX,
                                 uint32_t(Align(bs * L::kWeightBytes, 256U)) / 4U);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_copy_gm2ub_align(w, reinterpret_cast<__gm__ uint8_t*>(address), 1U, bs * L::kWeightBytes, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (bs * L::kWeightBytes) + (0U), uint32_t(math::align((bs * L::kWeightBytes) + (0U), 32U)) + (0U)); asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

__aicore__ inline bool Ep16TryPacketFlags(uint64_t slot, uint32_t count, __ubuf__ uint8_t* scratch,
                                      Ep16VectorEpoch& epoch)
{
    const uint32_t words = count * 8U;
    const uint32_t resultOffset = uint32_t(Align(words * 4U, 256U));
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(scratch, reinterpret_cast<__gm__ uint8_t*>(slot + 480U), count, 32U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U + 480U, math::align(32U, 32U) + 0U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    epoch.Count(reinterpret_cast<__ubuf__ uint32_t*>(scratch + resultOffset),
                reinterpret_cast<__ubuf__ uint32_t*>(scratch), 1U, words, words);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    return *reinterpret_cast<__ubuf__ uint32_t*>(scratch + resultOffset) == words;
}

__aicore__ inline void Ep16WaitPacketFlags(uint64_t slot, uint32_t count, __ubuf__ uint8_t* scratch,
                                       Ep16VectorEpoch& epoch)
{
    while (!Ep16TryPacketFlags(slot, count, scratch, epoch)) {}
}

template <class L>
__simd_vf__ inline void Ep16BuildRelayBitmapVF(__ubuf__ uint32_t* input, uint32_t bs, uint32_t source,
                                           __ubuf__ uint32_t* output)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t activeTokens = 8U, oneWord = 1U;
    auto tokens = asc_update_mask_b32(activeTokens);
    const auto oneMask = asc_update_mask_b32(oneWord);
    vector_int32_t lane = asc_arange(0), index, offset;
    vector_uint32_t expert, rank, group, bit, two, zero, one, relay, token, weights,
        doubled, weighted, sum, word, destination;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(two, 2U, all);
    asc_duplicate_scalar(weights, 1U, all);
    for (uint16_t b = 1U; b < 8U; ++b) {
        const auto weightMask = asc_ge_scalar(lane, int32_t(b), tokens);
        asc_mul_scalar(doubled, weights, 2U, all);
        asc_select(weights, doubled, weights, weightMask);
    }
    asc_mul_scalar(index, lane, int32_t(L::kTopK), all);
    for (uint16_t w = 0U; w < (bs + 31U) / 32U; ++w) {
        asc_duplicate_scalar(word, 0U, all);
        for (uint16_t batch = 0U; batch < 4U; ++batch) {
            if (uint32_t(w) * 32U + uint32_t(batch) * 8U >= bs) continue;
            const uint32_t remaining = bs - uint32_t(w) * 32U - uint32_t(batch) * 8U;
            activeTokens = remaining < 8U ? remaining : 8U;
            tokens = asc_update_mask_b32(activeTokens);
            asc_duplicate_scalar(token, 0U, all);
            for (uint16_t k = 0U; k < L::kTopK; ++k) {
                asc_add_scalar(offset, index, int32_t(k), all);
                expert = asc_gather(input + (uint32_t(w) * 32U + uint32_t(batch) * 8U) * L::kTopK,
                                    reinterpret_cast<vector_uint32_t&>(offset), tokens);
                const auto valid = asc_lt_scalar(expert, L::kNumExperts, tokens);
                asc_mul_scalar(rank, expert, ((1U << 20U) + L::kExpertsPerRank - 1U) / L::kExpertsPerRank, tokens);
                asc_shiftright_scalar(rank, rank, int16_t(20), tokens);
                asc_and(bit, rank, two, tokens);
                asc_shiftright_scalar(group, rank, int16_t(2), tokens);
                const auto crossBit = asc_ne_scalar(bit, source & 2U, valid);
                const auto crossGroup = asc_ne_scalar(group, source / 4U, valid);
                const auto match = asc_and(crossBit, crossGroup, all);
                asc_select(relay, one, zero, match);
                asc_or(token, token, relay, all);
            }
            const auto match = asc_ne_scalar(token, 0U, tokens);
            asc_select(weighted, weights, zero, match);
            asc_reduce_sum(sum, weighted, tokens);
            asc_shiftleft_scalar(sum, sum, int16_t(batch * 8U), all);
            asc_or(word, word, sum, all);
        }
        // Each bitmap word is 4B apart; aligned vector stores require 32B.
        asc_duplicate_scalar(destination, uint32_t(w), all);
        asc_scatter(output, word, destination, oneMask);
    }
}

__simd_vf__ inline void Ep16CountExpertHitsVF(__ubuf__ uint32_t* input, uint32_t words,
                                          uint32_t firstExpert, uint32_t experts,
                                          __ubuf__ uint32_t* output)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto allHalf = asc_create_mask_b16(PAT_ALL);
    uint32_t packedLanes = 64U;
    auto packedMask = asc_update_mask_b8(packedLanes);
    vector_uint16_t histogram, packed16;
    vector_uint8_t packed8;
    vector_uint32_t value, local, invalid, counts;
    asc_duplicate_scalar(histogram, uint16_t(0), allHalf);
    asc_duplicate_scalar(invalid, 255U, all);
    for (uint32_t offset = 0U; offset < words; offset += 64U) {
        uint32_t activeWords = words - offset < 64U ? words - offset : 64U;
        auto active = asc_update_mask_b32(activeWords);
        asc_loadalign(value, input + offset);
        const auto lower = asc_ge_scalar(value, firstExpert, active);
        const auto upper = asc_lt_scalar(value, firstExpert + experts, active);
        const auto match = asc_and(lower, upper, all);
        asc_add_scalar(local, value, 0U - firstExpert, all);
        asc_select(local, local, invalid, match);
        asc_pack_to_low(packed16, local);
        asc_pack_to_low(packed8, packed16);
        asc_frequency_histogram_bin0(histogram, packed8, packedMask);
    }
    asc_unpack_lower(counts, histogram);
    auto outputMask = asc_update_mask_b32(experts);
    asc_storealign(output, counts, outputMask);
}

// Sample only flags until all sources published; acquire the full snapshot afterwards.
__aicore__ inline void Ep16WaitCounts(uint64_t address, __ubuf__ uint8_t* snapshot,
                                  __ubuf__ uint8_t* scratch, Ep16VectorEpoch& epoch)
{
    auto* result = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 512U);
    for (;;) {
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_copy_gm2ub_align(scratch, reinterpret_cast<__gm__ uint8_t*>(address + 480U), 16U, 32U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U + 480U, math::align(32U, 32U) + 0U);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        epoch.Count(result, reinterpret_cast<__ubuf__ uint32_t*>(scratch), 1U, 128U, 128U);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        if (result[0] == 128U) break;
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_copy_gm2ub_align(snapshot, reinterpret_cast<__gm__ uint8_t*>(address), 1U, 8192U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (8192U) + (0U), uint32_t(math::align((8192U) + (0U), 32U)) + (0U)); asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
}

template <class L>
__aicore__ inline void Ep16PublishCounts(DispatchContext& ctx, uint32_t core, const typename L::BankLayout& mem,
                                     __ubuf__ uint8_t* w, Ep16VectorEpoch& epoch)
{
    using Wire = typename L::Wire;
    const uint32_t rank = ctx.view.rank, target = core - 24U, paired = rank ^ 2U;
    constexpr uint32_t frameOffset = L::kSenderMemory.counts;
    constexpr uint32_t sourceWeightsOffset = frameOffset + 512U;
    constexpr uint32_t sourceMaskOffset = sourceWeightsOffset + Align(8U * L::kWeightBytes, 32U);
    auto* frame = w + frameOffset;
    Ep16ReadRoutes<L>(uint64_t(ctx.expert_ids), w, mem.bs);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    Ep16FillWordsVF(reinterpret_cast<__ubuf__ uint32_t*>(frame), 0U, 128U);
    asc_sync_pipe(PIPE_V);
    Ep16CountExpertHitsVF(reinterpret_cast<__ubuf__ uint32_t*>(w), mem.bs * L::kTopK,
                                   target * L::kExpertsPerRank, L::kExpertsPerRank,
                                   reinterpret_cast<__ubuf__ uint32_t*>(frame));
    if (target == paired)
        Ep16BuildRelayBitmapVF<L>(reinterpret_cast<__ubuf__ uint32_t*>(w), mem.bs, rank,
                                           reinterpret_cast<__ubuf__ uint32_t*>(frame + Wire::kMirrorBitmapOffset));
    epoch.Copy(reinterpret_cast<__ubuf__ uint32_t*>(frame + 480U), 8U);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const bool cross = Wire::TwoHop(rank, target);
    const uint64_t address =
        cross ? uint64_t(ctx.view.peer_ptr(paired)) + mem.countRelay + Wire::RelayIndex(rank, target) * 512U
              : uint64_t(ctx.view.peer_ptr(target)) + mem.countRecv + rank * 512U;
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(address), frame, 1U, 512U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (512U) + (0U), uint32_t(math::align(512U, 32U)) + (0U));
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    for (uint32_t first = target * 8U; first < mem.bs; first += 16U * 8U) {
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        auto* routes = reinterpret_cast<__ubuf__ uint32_t*>(w);
        const uint32_t count = mem.bs - first < 8U ? mem.bs - first : 8U;
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_copy_gm2ub_align(w + sourceWeightsOffset, reinterpret_cast<__gm__ uint8_t*>(uint64_t(ctx.expert_scales) + uint64_t(first) * L::kWeightBytes), 1U, count * L::kWeightBytes, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (count * L::kWeightBytes) + (0U), uint32_t(math::align((count * L::kWeightBytes) + (0U), 32U)) + (0U)); asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        auto* weights = reinterpret_cast<__ubuf__ uint32_t*>(w + sourceWeightsOffset);
        auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(w + sourceMaskOffset);
        for (uint32_t i = 0U; i < count; ++i) {
            const uint32_t token = first + i;
            uint32_t experts[L::kTopK];
            for (uint32_t k = 0U; k < L::kTopK; ++k) experts[k] = routes[token * L::kTopK + k];
            const auto plan = Ep16PlanSource<L>(rank, experts, EpServerDedupEnabled(L::kCapacity, kRanks, true));
            masks[i] = plan.mask;
            for (uint32_t k = 0U; k < L::kTopK; ++k)
                weights[i * L::kTopK + k] =
                    experts[k] < L::kNumExperts ? Ep16SourceWeightBits(plan, k, weights[i * L::kTopK + k]) : 0U;
        }
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(ctx.source_mask) + uint64_t(first) * 4U), w + sourceMaskOffset, 1U, count * 4U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (count * 4U) + (0U), uint32_t(math::align(count * 4U, 32U)) + (0U));
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(ctx.source_weights) + uint64_t(first) * L::kWeightBytes), w + sourceWeightsOffset, 1U, count * L::kWeightBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (count * L::kWeightBytes) + (0U), uint32_t(math::align(count * L::kWeightBytes, 32U)) + (0U));
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}

template <class L>
__aicore__ inline void Ep16ForwardCounts(DispatchContext& ctx, uint32_t core, const typename L::BankLayout& mem,
                                     __ubuf__ uint8_t* w, Ep16VectorEpoch& epoch)
{
    using Wire = typename L::Wire;
    const uint32_t index = core - 40U, paired = ctx.view.rank ^ 2U;
    const uint64_t incoming = uint64_t(ctx.view.local_ptr()) + mem.countRelay + index * 512U;
    Ep16WaitPacketFlags(incoming, 1U, w + 8192U, epoch);
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_copy_gm2ub_align(w, reinterpret_cast<__gm__ uint8_t*>(incoming), 1U, 512U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (512U) + (0U), uint32_t(math::align((512U) + (0U), 32U)) + (0U)); asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(ctx.view.peer_ptr(Wire::TwoHopTargetRank(paired, index))) +
                mem.countRecv + paired * 512U), w, 1U, 512U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (512U) + (0U), uint32_t(math::align(512U, 32U)) + (0U)); asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// 源 token 发送及配对卡中转；逐槽通知保护输入和输出的复用。
// Preserve ll-smooth-next's arithmetic: BF16->FP32, smooth multiply,
// alpha=127/max, scale=1/alpha, RINT->FP16->INT8, including zero-row behavior.
__simd_vf__ inline void Ep16Prepare(__ubuf__ float* out, __ubuf__ bfloat16_t* input, uint32_t count)
{
    for (uint32_t offset = 0U; offset < count; offset += 64U) {
        uint32_t remaining = count - offset;
        const auto active = asc_update_mask_b32(remaining);
        vector_bfloat16_t source;
        vector_float converted;
        asc_loadalign_unpack(source, input + offset);
        asc_bfloat162float(converted, source, active, ASC_POSITION_EVEN);
        asc_storealign(out + offset, converted, active);
    }
}
__simd_vf__ inline void Ep16Products(__ubuf__ float* maximum, __ubuf__ float* products, __ubuf__ float* token,
                                 __ubuf__ float* smooth, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float total;
    asc_duplicate_scalar(total, 0.0f, all);
    for (uint32_t offset = 0U; offset < count; offset += 64U) {
        uint32_t remaining = count - offset;
        const auto active = asc_update_mask_b32(remaining);
        vector_float input, coeff, product, absolute;
        asc_loadalign(input, token + offset);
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
__simd_vf__ inline void Ep16Narrow(__ubuf__ int8_t* output, __ubuf__ float* products, float alpha, uint32_t count)
{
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
        vector_uint16_t packedValues;
        asc_loadalign(values, products + offset);
        asc_mul_scalar(values, values, alpha, active);
        asc_float2int32_rn_sat(rounded, values, active);
        asc_int322float_rn(values, rounded, active);
        asc_mul_scalar(values, values, 1.0f / 131072.0f, active);
        asc_mul_scalar(values, values, 1.0f, active);
        asc_mul_scalar(values, values, 131072.0f, active);
        asc_float2half_rn(fp16, values, active, ASC_POSITION_EVEN);
        asc_half2int8_rz_sat(int8, fp16, halves, ASC_POSITION_EVEN);
        asc_pack_to_low(packedValues, reinterpret_cast<vector_uint32_t&>(int8));
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(output + offset), packedValues, packed);
    }
}
// Ep16Pack only hidden bytes. The identity/header and every 32B epoch stay intact.
__simd_vf__ inline void Ep16Pack(__ubuf__ uint8_t* wire, __ubuf__ uint8_t* input, uint32_t bytes)
{
    for (uint32_t logical = 0U; logical < bytes; logical += 480U) {
        const uint32_t count = bytes - logical < 480U ? bytes - logical : 480U;
        for (uint32_t offset = 0U, remaining = count; offset < count; offset += 256U) {
            vector_uint8_t values;
            asc_loadalign(values, input + logical + offset);
            asc_storealign(wire + logical / 480U * 512U + offset, values, asc_update_mask_b8(remaining));
        }
    }
}
template <class L>
struct Ep16SenderIo {
    __ubuf__ uint8_t* tokens;
    Ep16VectorEpoch* epoch;
    uint32_t pending = 0U;
    __aicore__ inline void BeginTokens() {}
    __aicore__ inline void Acquire(uint32_t slot)
    {
        // 首次初始化后只由MTE2覆盖payload；本槽最后一份输出完成后才允许搬入。
        if (pending & (1U << slot)) {
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(slot));
            pending &= ~(1U << slot);
        }
    }
    __aicore__ inline void Record(uint32_t slot)
    {
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(slot));
        pending |= 1U << slot;
    }
    __aicore__ inline void FinishTokenLoads()
    {
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }
    __aicore__ inline void FinishTokenWrites()
    {
        for (uint32_t slot = 0U; slot < kLocalBatchTokens; ++slot)
            if (pending & (1U << slot)) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(slot));
        // MTE2消费完回执后，复用已被MTE3消费的通知0接回MTE3，不申请第9个同方向编号。
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    __aicore__ inline void InitializeToken(uint32_t offset)
    {
        auto* token = tokens + offset - L::kLocalTokenOffset;
        // 每轮每槽只初始化一次：权重后的padding和元数据区清零，所有fragment的flag持有本轮epoch。
        Ep16FillWordsVF(reinterpret_cast<__ubuf__ uint32_t*>(
                                     token + L::kFlagOffset - L::kZeroPaddingBytes),
                                 0U, L::kZeroPaddingBytes / 4U);
        for (uint32_t fragment = 0U; fragment < L::kLocalFragments; ++fragment) {
            epoch->Copy(reinterpret_cast<__ubuf__ uint32_t*>(
                            token + LocalFragmentFlagOffset(fragment)),
                        L::kFlagBytes / 4U);
        }
    }
    __aicore__ inline void TokenInitReady(uint32_t)
    {
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    __aicore__ inline void ReadTokenBlocks(uint64_t address, uint32_t offset, uint16_t blocks, uint32_t bytes,
                                           uint32_t dstStride, uint8_t rightPadding)
    {
        // GM连续、UB步长单位32 B；padding仅写UB，不扩大GM读取范围，不在每条搬运后等待。
        asc_copy_gm2ub_align(tokens + offset - L::kLocalTokenOffset, reinterpret_cast<__gm__ uint8_t*>(address), blocks, bytes, 0U, rightPadding, rightPadding != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (bytes) + (0U), uint32_t(math::align((bytes) + (rightPadding), 32U)) + (dstStride * 32U));
    }
    __aicore__ inline void TokenLoaded(uint32_t slot)
    {
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, event_t(slot));
    }
    __aicore__ inline void WaitLoad(uint32_t slot)
    {
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, event_t(slot));
    }
};
// 一个字段可跨多个 fragment；GM 连续，UB 每 480 B 跳过 32 B epoch。
template <class L, class IO>
__aicore__ inline void Ep16ReadLocalField(IO& io, uint64_t address, uint32_t buffer, uint32_t logical, uint32_t bytes)
{
    while (bytes) {
        const uint32_t within = logical % L::kLocalFragmentPayloadBytes;
        const uint32_t full = within == 0U ? bytes / L::kLocalFragmentPayloadBytes : 0U;
        const uint32_t count = full ? full : 1U;
        const uint32_t n =
            full ? L::kLocalFragmentPayloadBytes
                 : (bytes < L::kLocalFragmentPayloadBytes - within ? bytes : L::kLocalFragmentPayloadBytes - within);
        const uint32_t padding = full ? 0U : uint32_t(Align(n, 32U)) - n;
        io.ReadTokenBlocks(address, buffer + LocalPayloadOffset(logical), uint16_t(count), n,
                           full ? L::kFlagBytes / 32U : 0U, uint8_t(padding));
        const uint32_t copied = count * n;
        address += copied;
        logical += copied;
        bytes -= copied;
    }
}
template <class L, class IO>
__aicore__ inline void Ep16ReadLocalToken(IO& io, const LocalSenderLaunchArgs& args, uint32_t token, uint32_t buffer)
{
    Ep16ReadLocalField<L>(io, args.hidden + uint64_t(token) * L::kHiddenBytes, buffer, 0U, L::kHiddenBytes);
    if constexpr (L::kScaleBytes > 0U)
        Ep16ReadLocalField<L>(io, args.scales + uint64_t(token) * L::kScaleBytes, buffer, L::kScalesUbOffset,
                          L::kScaleBytes);
    Ep16ReadLocalField<L>(io, args.weights + uint64_t(token) * L::kWeightBytes, buffer, L::kWeightOffset,
                      L::kWeightBytes);
}

// Six independent 64-expert bins use the production CountSource histogram
// pattern. Inactive tail lanes and experts outside a bin map to ignored bin255.
template <class L>
__aicore__ inline void Ep16SeedSenderCounts(__ubuf__ uint32_t* routes,
                                        __ubuf__ uint32_t* seen, uint32_t firstToken)
{
    const uint32_t end = firstToken * L::kTopK;
    for (uint32_t block = 0U; block < (L::kNumExperts + 63U) / 64U; ++block) {
        const uint32_t lo = block * 64U;
        const uint32_t experts = L::kNumExperts - lo < 64U ? L::kNumExperts - lo : 64U;
        Ep16CountExpertHitsVF(routes, end, lo, experts, seen + lo);
    }
}

template <class L, class Routes>
__aicore__ inline bool Ep16HasCombineRoutes(const Routes& routes, uint32_t firstToken, uint32_t count)
{
    for (uint32_t token = firstToken; token < firstToken + count; ++token) {
        uint32_t experts[L::kTopK];
        for (uint32_t k = 0U; k < L::kTopK; ++k) experts[k] = routes[token * L::kTopK + k];
        if (!Ep16SupportsCombine<L>(experts, EpServerDedupEnabled(L::kCapacity, kRanks, true))) return false;
    }
    return true;
}

template <class L>
__aicore__ inline void Ep16SendPackets(const LocalSenderLaunchArgs& args, uint32_t core, const typename L::BankLayout& mem,
                                   __ubuf__ uint8_t* w, Ep16VectorEpoch& epoch)
{
    using Wire = typename L::Wire;
    const auto segment = Ep16TokenSegment(args.bs, core);
    auto* routes = reinterpret_cast<__ubuf__ uint32_t*>(w);
    auto* seen = reinterpret_cast<__ubuf__ uint32_t*>(w + L::kSenderMemory.counts);
    const auto* bases = reinterpret_cast<const __gm__ uint64_t*>(args.recvBases);
    const uint32_t paired = args.rank ^ kRelayPairedRankBit;
    Ep16ReadRoutes<L>(args.expertIds, w, args.bs);
    // Validate the existing PUT1 return contract before publishing any payload.
    EP_DEVICE_ASSERT(Ep16HasCombineRoutes<L>(routes, segment.first, segment.count));
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    Ep16SeedSenderCounts<L>(routes, seen, segment.first);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if constexpr (L::kInputMode == Ep16InputMode::SharedSmoothInt8) {
        // One shared table per sender core, one quantization per source token.
        asc_copy_gm2ub_align(w + L::kSenderMemory.smooth, reinterpret_cast<__gm__ uint8_t*>(args.scales), 1U, L::kHiddenElems * 4U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kHiddenElems * 4U) + (0U), uint32_t(math::align((L::kHiddenElems * 4U) + (0U), 32U)) + (0U));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    Ep16SenderIo<L> io{w + L::kLocalTokenOffset, &epoch};
    io.BeginTokens();
    // Initialize each reusable slot once for this epoch. Acquire protects all
    // subsequent Scalar/MTE2 overwrites while batches larger than eight wrap.
    for (uint32_t slot = 0U; slot < segment.count && slot < kLocalBatchTokens; ++slot)
        io.InitializeToken(L::kLocalTokenOffset + slot * L::kLocalSlotBytes);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    const uint64_t local = bases[args.rank];
    const uint64_t countFrame = local + mem.countRecv + uint64_t(paired) * 512U;
    bool bitmapAttempted = false, bitmapReady = false;
    uint32_t nextSlot = 0U;
    for (uint32_t token = segment.first; token < segment.first + segment.count; ++token) {
        uint32_t header[L::kTopK + 1U], direct[L::kTopK], directCount = 0U;
        uint32_t trailerExperts[8];
        for (uint32_t k = 0U; k < 8U; ++k) trailerExperts[k] = Wire::kInvalidExpertId;
        bool fits = false;
        {
            for (uint32_t i = 0U; i <= L::kTopK; ++i) header[i] = 0U;
            fits = true;
            for (uint32_t k = 0U; k < L::kTopK; ++k) {
                const uint32_t expert = routes[token * L::kTopK + k];
                if (expert >= L::kNumExperts) {
                    trailerExperts[k] = Wire::kInvalidExpertId;
                    continue;
                }
                trailerExperts[k] = expert;
                const uint32_t q = seen[expert], dest = expert / L::kExpertsPerRank;
                if (q >= args.bs) {
                    fits = false;
                    break;
                }
                seen[expert] = q + 1U;
                const uint32_t descriptor = Wire::Descriptor(args.bs, dest, expert % L::kExpertsPerRank, args.rank, q);
                if (Wire::TwoHop(args.rank, dest))
                    header[1U + header[0]++] = descriptor;
                else
                    direct[directCount++] = descriptor;
            }
        }
        EP_DEVICE_ASSERT(fits);
        if (!header[0] && !directCount) continue;
        const uint32_t slot = nextSlot++ % kLocalBatchTokens,
                       offset = L::kLocalTokenOffset + slot * L::kLocalSlotBytes;
        io.Acquire(slot);
        // Acquire has retired this slot before its new header or payload is written.
        if (header[0]) {
            auto* tail = reinterpret_cast<__ubuf__ uint32_t*>(w + offset + L::kPacket.headerOffset);
            for (uint32_t word = 0U; word <= L::kTopK; ++word) tail[word] = header[word];
        }
        {
            auto* trailerWords = reinterpret_cast<__ubuf__ uint32_t*>(
                w + offset + Wire::kIdentityTrailerPhysical);
            trailerWords[0U] = token;
            for (uint32_t p = 0U; p < Wire::kIdentityExpertWords; ++p) {
                const uint32_t hi = p * 2U + 1U < L::kTopK ? trailerExperts[p * 2U + 1U] : Wire::kInvalidExpertId;
                trailerWords[p + 1U] = trailerExperts[p * 2U] | (hi << 16U);
            }
            trailerWords[Wire::kIdentitySourceWord] = args.rank;
            trailerWords[Wire::kIdentityVersionWord] = Wire::kIdentityVersion;
            trailerWords[Wire::kIdentityVersionWord + 1U] = 0U;
        }
        io.TokenInitReady(slot);
        if constexpr (L::kInputMode == Ep16InputMode::SharedSmoothInt8) {
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_copy_gm2ub_align(w + L::kSenderMemory.input, reinterpret_cast<__gm__ uint8_t*>(args.hidden + uint64_t(token) * L::kHiddenElems * 2U), 1U, L::kHiddenElems * 2U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kHiddenElems * 2U) + (0U), uint32_t(math::align((L::kHiddenElems * 2U) + (0U), 32U)) + (0U));
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            auto* fp32 = reinterpret_cast<__ubuf__ float*>(w + L::kSenderMemory.fp32);
            auto* products = reinterpret_cast<__ubuf__ float*>(w + L::kSenderMemory.products);
            auto* scalar = reinterpret_cast<__ubuf__ float*>(w + L::kSenderMemory.scalar);
            auto* quantized = reinterpret_cast<__ubuf__ int8_t*>(w + L::kSenderMemory.quantized);
            Ep16Prepare(
                fp32, reinterpret_cast<__ubuf__ bfloat16_t*>(w + L::kSenderMemory.input), L::kHiddenElems);
            asc_sync_pipe(PIPE_V);
            Ep16Products(
                scalar, products, fp32, reinterpret_cast<__ubuf__ float*>(w + L::kSenderMemory.smooth),
                L::kHiddenElems);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            const float maximum = scalar[0];
            const float alpha = maximum == 0.0f ? 0.0f : 127.0f / maximum;
            const float dequant = maximum == 0.0f ? 0.0f : 1.0f / alpha;
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            if (maximum == 0.0f)
                Ep16FillWordsVF(
                    reinterpret_cast<__ubuf__ uint32_t*>(w + L::kSenderMemory.quantized),
                    0U, L::kHiddenElems / 4U);
            else
                Ep16Narrow(quantized, products, alpha, L::kHiddenElems);
            asc_sync_pipe(PIPE_V);
            Ep16Pack(w + offset, reinterpret_cast<__ubuf__ uint8_t*>(quantized),
                                            L::kHiddenBytes);
            *reinterpret_cast<__ubuf__ float*>(w + offset + LocalPayloadOffset(L::kScalesUbOffset)) = dequant;
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            Ep16ReadLocalField<L>(io, args.weights + uint64_t(token) * L::kWeightBytes, offset, L::kWeightOffset,
                              L::kWeightBytes);
        } else {
            Ep16ReadLocalToken<L>(io, args, token, offset);
        }
        io.TokenLoaded(slot);
        io.WaitLoad(slot);
        {
            // IdentityTrailer is written by Scalar for every emitted token, including direct-only tokens.
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        }
        for (uint32_t k = 0U; k < directCount; ++k) {
            const uint32_t descriptor = direct[k];
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(bases[descriptor & 15U] + mem.recv + uint64_t(descriptor >> 4U) * L::kLocalSlotBytes), w + offset, 1U, L::kLocalSlotBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kLocalSlotBytes) + (0U), uint32_t(math::align(L::kLocalSlotBytes, 32U)) + (0U));
        }
        if (header[0])
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(bases[paired] + mem.mirror + uint64_t(token) * L::kLocalSlotBytes), w + offset, 1U, L::kLocalSlotBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kLocalSlotBytes) + (0U), uint32_t(math::align(L::kLocalSlotBytes, 32U)) + (0U));
        io.Record(slot);
        // One nonblocking probe after the first submitted packet. A miss never
        // waits for count publication or delays later source packets on that wait.
        if (!bitmapAttempted) {
            bitmapAttempted = true;
            if (Ep16TryPacketFlags(countFrame, 1U, w + L::kLocalIndexOffset, epoch)) {
                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_copy_gm2ub_align(w + L::kSenderMemory.bitmap, reinterpret_cast<__gm__ uint8_t*>(countFrame + Wire::kMirrorBitmapOffset), 1U, args.bs > 256U ? Wire::kMirrorBitmapBytes : 32U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (args.bs > 256U ? Wire::kMirrorBitmapBytes : 32U) + (0U), uint32_t(math::align((args.bs > 256U ? Wire::kMirrorBitmapBytes : 32U) + (0U), 32U)) + (0U)); asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
                bitmapReady = true;
            }
        }
    }
    if (!bitmapReady) {
        Ep16WaitPacketFlags(countFrame, 1U, w + L::kLocalIndexOffset, epoch);
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0); asc_copy_gm2ub_align(w + L::kSenderMemory.bitmap, reinterpret_cast<__gm__ uint8_t*>(countFrame + Wire::kMirrorBitmapOffset), 1U, args.bs > 256U ? Wire::kMirrorBitmapBytes : 32U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (args.bs > 256U ? Wire::kMirrorBitmapBytes : 32U) + (0U), uint32_t(math::align((args.bs > 256U ? Wire::kMirrorBitmapBytes : 32U) + (0U), 32U)) + (0U)); asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }
    auto* bitmap = reinterpret_cast<__ubuf__ uint32_t*>(w + L::kSenderMemory.bitmap);
    for (uint32_t token = segment.first; token < segment.first + segment.count; ++token) {
        if (!(bitmap[token / 32U] & (1U << (token % 32U)))) continue;
        const uint64_t mirror = local + mem.mirror + uint64_t(token) * L::kLocalSlotBytes;
        Ep16WaitPacketFlags(mirror, L::kLocalFragments, w + L::kLocalIndexOffset, epoch);
        const uint32_t slot = nextSlot++ % kLocalBatchTokens,
                       offset = L::kLocalTokenOffset + slot * L::kLocalSlotBytes;
        io.Acquire(slot);
        asc_copy_gm2ub_align(w + offset, reinterpret_cast<__gm__ uint8_t*>(mirror), 1U, L::kLocalSlotBytes, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kLocalSlotBytes) + (0U), uint32_t(math::align((L::kLocalSlotBytes) + (0U), 32U)) + (0U));
        io.TokenLoaded(slot);
        io.WaitLoad(slot);
        // Payload notification is consumed on MTE3; Scalar header reads require
        // this separate dependency. First candidate uses a ready batch of one.
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
        auto* header = reinterpret_cast<__ubuf__ uint32_t*>(w + offset + L::kPacket.headerOffset);
        const uint32_t relay = header[0];
        EP_DEVICE_ASSERT(relay > 0U && relay <= L::kTopK);
        for (uint32_t k = 0U; k < relay; ++k) {
            const uint32_t descriptor = header[1U + k];
            EP_DEVICE_ASSERT((descriptor >> 4U) < L::kNumExperts * args.bs);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(bases[descriptor & 15U] + mem.recv + uint64_t(descriptor >> 4U) * L::kLocalSlotBytes), w + offset, 1U, L::kLocalSlotBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kLocalSlotBytes) + (0U), uint32_t(math::align(L::kLocalSlotBytes, 32U)) + (0U));
        }
        io.Record(slot);
    }
    io.FinishTokenLoads();
    io.FinishTokenWrites();
}

// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// 接收规划、flags 扫描和输出；PUT1 元数据搬出后才归还输入槽。
template <class L>
struct Ep16ReceiverIo {
    __ubuf__ uint8_t* workspace;
    DispatchContext* ctx;
    uint32_t pending = 0U;
    __aicore__ inline void Init() {}
    __aicore__ inline void BeginTokens() {}
    __aicore__ inline void SampleToVector()
    {
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7); asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
    }
    __aicore__ inline void VectorToMte2()
    {
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7); asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
    }
    __aicore__ inline void Sample(uint64_t address, uint32_t offset)
    {
        asc_copy_gm2ub_align(workspace + offset, reinterpret_cast<__gm__ uint8_t*>(address + 480U), L::kLocalFragments, 32U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (32U) + (480U), uint32_t(math::align((32U) + (0U), 32U)) + (0U));
    }
    __aicore__ inline void Acquire(uint32_t group)
    {
        const uint32_t bit = 1U << group;
        // 覆盖UB组或复用其输入事件前等待本组搬出；其他组不排空，短批也按整组回收。
        if (pending & bit) {
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(group));
            pending &= ~bit;
        }
    }
    __aicore__ inline void Load(uint64_t address, uint32_t offset, uint32_t channel)
    {
        // 每512 B读480 B，去掉epoch后按实际packet长度在UB紧排。
        asc_copy_gm2ub_align(workspace + offset, reinterpret_cast<__gm__ uint8_t*>(address), L::kLocalFragments, 480U, 0U, 0U, 0U != 0U, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, (480U) + (32U), uint32_t(math::align((480U) + (0U), 32U)) + (0U));
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, event_t(channel));
    }
    __aicore__ inline void WaitLoad(uint32_t channel)
    {
        // LL payload has no Vector consumer after identity preparation is disabled.
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, event_t(channel));
    }
    __aicore__ inline void OutputRow(uint32_t offset, uint32_t row)
    {
        // WaitLoad 已将 payload 的 MTE2 完成连接到 MTE3；原始数据没有 Vector 消费者。
        auto* token = workspace + offset;
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(ctx->expand_x) + uint64_t(row) * L::kHiddenBytes), token, 1U, L::kHiddenBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kHiddenBytes) + (0U), uint32_t(math::align(L::kHiddenBytes, 32U)) + (0U));
        if constexpr (L::kScaleBytes > 0U)
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(ctx->dynamic_scales) + uint64_t(row) * L::kScaleBytes), token + L::kScalesUbOffset, 1U, L::kScaleBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kScaleBytes) + (0U), uint32_t(math::align(L::kScaleBytes, 32U)) + (0U));
    }
    __aicore__ inline void Record(uint32_t group)
    {
        // 完成通知位于整组DMA之后，下一次覆盖组中任意槽前消费。
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(group));
        pending |= 1U << group;
    }
    __aicore__ inline void Flush()
    {
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    __aicore__ inline void Finish()
    {
        for (uint32_t group = 0U; group < kReceiverGroups; ++group)
            if (pending & (1U << group)) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(group));
        // 全部组完成经MTE2连接到MTE3_S；组DMA完成也保证其输入通知已被Vector消费。
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        Flush();
        pending = 0U;
    }
};
// snapshot[source][128 words]: first L words are counts.
template <class L>
__simd_vf__ inline void Ep16BuildExpertPrefixesVF(__ubuf__ uint32_t* input, __ubuf__ uint32_t* output)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0), shiftIndex, zeroIndex;
    vector_uint32_t position, source, expert, index, count, scan, shifted, sum, broadcast, carry, wrap, zero,
        sourceMask;
    asc_duplicate_scalar(carry, 0U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(zeroIndex, 0, all);
    asc_duplicate_scalar(sourceMask, 15U, all);
    for (uint16_t batch = 0U; batch < (L::kNumExperts + 63U) / 64U; ++batch) {
        asc_add_scalar(position, reinterpret_cast<vector_uint32_t&>(lane), batch * 64U, all);
        asc_and(source, position, sourceMask, all);
        asc_shiftright_scalar(expert, position, int16_t(4), all);
        asc_shiftleft_scalar(index, source, int16_t(7), all);
        asc_add(index, index, expert, all);
        const auto active = asc_lt_scalar(position, L::kNumExperts, all);
        count = asc_gather(input, index, all);
        asc_select(count, count, zero, active);
        scan = count;
        for (uint32_t step = 1U; step < 64U; step <<= 1U) {
            asc_add_scalar(shiftIndex, lane, int32_t(64U - step), all);
            asc_and(shiftIndex, shiftIndex, reinterpret_cast<vector_int32_t&>(wrap), all);
            asc_gather(shifted, scan, reinterpret_cast<vector_uint32_t&>(shiftIndex));
            const auto shiftedActive = asc_ge_scalar(lane, int32_t(step), all);
            asc_select(shifted, shifted, zero, shiftedActive);
            asc_add(scan, scan, shifted, all);
        }
        asc_add(scan, scan, carry, all);
        asc_storealign(output + batch * 64U, scan, all);
        asc_reduce_sum(sum, count, all);
        asc_gather(broadcast, sum, reinterpret_cast<vector_uint32_t&>(zeroIndex));
        asc_add(carry, carry, broadcast, all);
    }
}
// Upper-bound steps follow E; valid rows are below prefix[E-1].
// Empty experts/sources produce repeated prefix values and are skipped by >row.
template <class L>
__simd_vf__ inline void Ep16BuildReceiveSlotsVF(__ubuf__ uint32_t* input, __ubuf__ uint32_t* output,
                                            uint32_t begin, uint32_t tasks, uint32_t bs)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t row, lower, upper, middle, value, next, prior, index, zero, slot;
    asc_duplicate_scalar(zero, 0U, all);
    for (uint16_t batch = 0U; batch < (tasks + 63U) / 64U; ++batch) {
        const uint32_t left = tasks - batch * 64U;
        uint32_t n = left < 64U ? left : 64U;
        auto active = asc_update_mask_b32(n);
        asc_add_scalar(row, reinterpret_cast<vector_uint32_t&>(lane), begin + batch * 64U, all);
        asc_duplicate_scalar(lower, 0U, all);
        asc_duplicate_scalar(upper, L::kNumExperts, all);
        for (uint16_t step = 0U; step < CeilLog2(L::kNumExperts + 1U); ++step) {
            asc_add(middle, lower, upper, all);
            asc_shiftright_scalar(middle, middle, int16_t(1), all);
            value = asc_gather(input, middle, active);
            const auto takeUpper = asc_lt(row, value, active);
            asc_add_scalar(next, middle, 1U, all);
            asc_select(upper, middle, upper, takeUpper);
            asc_select(lower, lower, next, takeUpper);
        }
        const auto hasPrevious = asc_ge_scalar(lower, 1U, active);
        asc_add_scalar(index, lower, UINT32_MAX, all);
        asc_select(index, index, zero, hasPrevious);
        prior = asc_gather(input, index, active);
        asc_select(prior, prior, zero, hasPrevious);
        asc_sub(slot, row, prior, active);
        asc_mul_scalar(index, lower, bs, active);
        asc_add(slot, slot, index, active);
        asc_storealign(output + batch * 64U, slot, active);
    }
}
struct Ep16ReceiverRange {
    uint32_t begin, tasks;
    __aicore__ constexpr Ep16ReceiverRange(uint32_t total, uint32_t receiver)
        : begin(total * receiver / 32U), tasks(total * (receiver + 1U) / 32U - begin)
    {
    }
};

template <class L>
struct Ep16Receiver {
    Ep16ReceiverIo<L>& io;
    __ubuf__ uint8_t* w;
    Ep16VectorEpoch& epoch;
    uint64_t recv;
    uint32_t localRank = 0U, bs = 0U, beginRow = 0U;
    uint32_t pendingOffset = L::ReceiverWorkspace::pending, nextOffset = L::ReceiverWorkspace::nextPending;
    uint32_t slotTask[kReceiverSlots] = {};
    using Workspace = typename L::ReceiverWorkspace;
    using Wire = typename L::Wire;
    __aicore__ inline void InitPending(uint32_t tasks)
    {
        auto* p = reinterpret_cast<__ubuf__ uint32_t*>(w + pendingOffset);
        for (uint32_t i = 0U; i < tasks; ++i) p[i] = i;
    }
    __aicore__ inline uint32_t TaskSlot(uint32_t i)
    {
        return reinterpret_cast<__ubuf__ uint32_t*>(w + Workspace::taskSlots)[i];
    }
    __aicore__ inline uint32_t Pending(uint32_t i)
    {
        return reinterpret_cast<__ubuf__ uint32_t*>(w + pendingOffset)[i];
    }
    __aicore__ inline void Retain(uint32_t i, uint32_t task)
    {
        reinterpret_cast<__ubuf__ uint32_t*>(w + nextOffset)[i] = task;
    }
    __aicore__ inline void SwapPending()
    {
        const uint32_t old = pendingOffset;
        pendingOffset = nextOffset;
        nextOffset = old;
    }
    __aicore__ inline uint64_t Address(uint32_t taskSlot) const
    {
        return recv + uint64_t(taskSlot) * L::kSlotBytes;
    }
    __aicore__ inline uint64_t Check(const uint32_t* taskSlots, uint32_t count)
    {
        io.VectorToMte2();
        for (uint32_t i = 0U; i < count; ++i)
            io.Sample(Address(taskSlots[i]), Workspace::flags + i * Workspace::flagStride);
        io.SampleToVector();
        auto* results = reinterpret_cast<__ubuf__ uint32_t*>(w + Workspace::flagWords);
        constexpr uint32_t wordsPerPacket = L::kLocalFragments * 8U;
        epoch.Count(results, reinterpret_cast<__ubuf__ uint32_t*>(w + Workspace::flags),
                    count, wordsPerPacket, Workspace::flagStride / 4U);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        uint64_t ready = 0U;
        for (uint32_t i = 0U; i < count; ++i)
            if (results[i * 8U] == wordsPerPacket) ready |= uint64_t(255U) << (i * 8U);
        return ready;
    }
    __aicore__ inline void Acquire(uint32_t slot)
    {
        io.Acquire(slot);
    }
    __aicore__ inline void LoadTask(uint32_t taskSlot, uint32_t slot)
    {
        slotTask[slot] = taskSlot;
        io.Load(Address(taskSlot), slot * L::kSlotBytes, slot);
    }
    __aicore__ inline void WaitLoad(uint32_t slot)
    {
        io.WaitLoad(slot);
    }
    __aicore__ inline void OutputRow(uint32_t slot, uint32_t row)
    {
        io.OutputRow(slot * L::kSlotBytes, row);
    }
    __aicore__ inline void DecodeRowMetaBatch(const uint32_t* readySlots, const uint32_t* readyRows,
                                              const uint32_t* readyTasks, uint32_t readyCount)
    {
        // One wave MTE2_S wait for up to 8 disjoint UB slots, overlapped while MTE3 drains payload output to GM.
        asc_sync_pipe(PIPE_ALL);
        for (uint32_t j = 0U; j < readyCount; ++j) {
            const uint32_t slot = readySlots[j], row = readyRows[j], taskSlot = readyTasks[j];
            const uint32_t bucket = taskSlot / bs;
            const uint32_t localExpert = bucket / 16U;
            const uint32_t source = bucket % 16U;
            const uint32_t expert = localRank * Wire::kExpertsPerRankEp16 + localExpert;
            auto* trailerSrc = reinterpret_cast<__ubuf__ uint32_t*>(
                w + slot * L::kSlotBytes + Wire::kIdentityTrailerUbOffset);
            auto* weightSrc = reinterpret_cast<__ubuf__ uint32_t*>(
                w + slot * L::kSlotBytes + Wire::kWeightsUbOffset);
            const uint32_t tokenId = trailerSrc[0U];
            const uint32_t srcRank = trailerSrc[Wire::kIdentitySourceWord];
            const uint32_t version = trailerSrc[Wire::kIdentityVersionWord];
            EP_DEVICE_ASSERT(version == Wire::kIdentityVersion && srcRank == source && tokenId < bs);
            uint32_t matchedK = Wire::kTopKEp16;
            uint32_t experts[L::kTopK];
            for (uint32_t k = 0U; k < L::kTopK; ++k) {
                const uint32_t pair = trailerSrc[1U + k / 2U];
                experts[k] = (pair >> ((k % 2U) * 16U)) & 0xFFFFU;
                if (experts[k] == expert) matchedK = k;
            }
            EP_DEVICE_ASSERT(matchedK < Wire::kTopKEp16);
            const auto plan = Ep16PlanGroup<L>(source, experts, localRank >> 2U,
                                                      EpServerDedupEnabled(L::kCapacity, kRanks, true));
            const bool reduced = plan.owner != L::kTopK;
            const bool firstHop = reduced && matchedK == plan.owner;
            const uint32_t type = !reduced ? uint32_t(EpServerDedupTokenType::Direct) :
                (firstHop ? uint32_t(EpServerDedupTokenType::FirstHop) :
                            uint32_t(EpServerDedupTokenType::Terminal));
            uint32_t destination0 = source, destination1 = tokenId, destination2 = matchedK;
            if (reduced && !firstHop) {
                uint32_t ordinal = 0U;
                for (uint32_t member = 0U; member <= matchedK; ++member)
                    if ((plan.mask & (1U << member)) && member != plan.owner) ++ordinal;
                destination0 = 0U;
                destination1 = plan.reducer;
                destination2 = (source * bs + tokenId) * L::kTopK + ordinal;
            }
            const uint32_t metaOffset = Workspace::rowMeta + slot * Workspace::rowMetaStride;
            auto* typeDst = reinterpret_cast<__ubuf__ uint32_t*>(w + metaOffset);
            auto* destinationDst = reinterpret_cast<__ubuf__ uint32_t*>(w + metaOffset + 32U);
            auto* relayDst = reinterpret_cast<__ubuf__ uint32_t*>(w + metaOffset + 64U);
            typeDst[0U] = type;
            destinationDst[0U] = destination0;
            destinationDst[1U] = destination1;
            destinationDst[2U] = destination2;
            if (firstHop) {
                for (uint32_t k = 0U; k < L::kTopK * 2U; ++k) relayDst[k] = 0U;
                uint32_t members = 0U;
                for (uint32_t k = 0U; k < L::kTopK; ++k)
                    if (plan.mask & (1U << k)) relayDst[2U * members++ + 1U] = weightSrc[k];
                relayDst[0U] = members - 1U;
            }
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(io.ctx->token_type) + uint64_t(row) * 4U), w + metaOffset, 1U, 4U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (4U) + (0U), uint32_t(math::align(4U, 32U)) + (0U));
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(io.ctx->destination_index) + uint64_t(row) * 12U), w + metaOffset + 32U, 1U, 12U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (12U) + (0U), uint32_t(math::align(12U, 32U)) + (0U));
            if (firstHop)
                asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(io.ctx->relay_read_index) + uint64_t(row) * L::kTopK * 8U), w + metaOffset + 64U, 1U, L::kTopK * 8U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kTopK * 8U) + (0U), uint32_t(math::align(L::kTopK * 8U, 32U)) + (0U));
            // The same slot event protects payload and all three metadata DMA sources.
            io.Record(slot);
        }
        // Release UB read ownership before the next batch's MTE2 loads can reuse any of these slots.
        asc_sync_pipe(PIPE_ALL);
    }
};
template <class L, class IO>
__aicore__ inline void Ep16ReceiveReadyPackets(IO& io, uint32_t begin, uint32_t tasks)
{
    io.InitPending(tasks);
    uint32_t remaining = tasks, issued = 0U;
    while (remaining) {
        uint32_t waiting = 0U;
        for (uint32_t batch = 0U; batch < remaining; batch += 8U) {
            const uint32_t count = remaining - batch < 8U ? remaining - batch : 8U;
            uint32_t ids[8], slots[8];
            for (uint32_t i = 0U; i < count; ++i) {
                ids[i] = io.Pending(batch + i);
                slots[i] = io.TaskSlot(ids[i]);
            }
            const uint64_t flags = io.Check(slots, count);
            uint32_t readySlots[8], readyRows[8], readyTasks[8], readyCount = 0U;
            for (uint32_t i = 0U; i < count; ++i) {
                if (((flags >> (8U * i)) & 255U) != 255U) {
                    io.Retain(waiting++, ids[i]);
                    continue;
                }
                const uint32_t slot = issued % 8U;
                const uint32_t row = begin + ids[i];
                io.Acquire(slot);
                io.LoadTask(slots[i], slot);
                io.WaitLoad(slot);
                io.OutputRow(slot, row);
                readySlots[readyCount] = slot;
                readyRows[readyCount] = row;
                readyTasks[readyCount] = slots[i];
                ++readyCount;
                ++issued;
            }
            if (readyCount) io.DecodeRowMetaBatch(readySlots, readyRows, readyTasks, readyCount);
        }
        io.SwapPending();
        remaining = waiting;
    }
}
template <class L>
__aicore__ inline void Ep16ReceivePackets(DispatchContext& ctx, uint32_t core, const typename L::BankLayout& mem,
                                      __ubuf__ uint8_t* w, Ep16VectorEpoch& epoch)
{
    using Workspace = typename L::ReceiverWorkspace;
    Ep16WaitCounts(uint64_t(ctx.view.local_ptr()) + mem.countRecv, w, w + Workspace::control, epoch);
    Ep16BuildExpertPrefixesVF<L>(reinterpret_cast<__ubuf__ uint32_t*>(w),
                                          reinterpret_cast<__ubuf__ uint32_t*>(w + Workspace::prefix));
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    auto* prefix = reinterpret_cast<__ubuf__ uint32_t*>(w + Workspace::prefix);
    const uint32_t total = prefix[L::kNumExperts - 1U];
    EP_DEVICE_ASSERT(total <= 16U * mem.bs * L::kTopK);
    if (core == 24U) {
        auto* totals = reinterpret_cast<__ubuf__ int64_t*>(w + Workspace::totals);
        uint32_t previous = 0U;
        for (uint32_t e = 0U; e < L::kExpertsPerRank; ++e) {
            const uint32_t inclusive = prefix[e * 16U + 15U];
            totals[e] = int64_t(inclusive - previous);
            previous = inclusive;
        }
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(ctx.send_counts)), w + Workspace::prefix, 1U, L::kNumExperts * 4U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kNumExperts * 4U) + (0U), uint32_t(math::align(L::kNumExperts * 4U, 32U)) + (0U)); asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0); asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(uint64_t(ctx.expert_token_nums)), w + Workspace::totals, 1U, L::kExpertsPerRank * 8U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (L::kExpertsPerRank * 8U) + (0U), uint32_t(math::align(L::kExpertsPerRank * 8U, 32U)) + (0U)); asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    const Ep16ReceiverRange range(total, core - 24U);
    epoch.ReleaseInput();
    Ep16ReceiverIo<L> io{w, &ctx};
    io.Init();
    io.BeginTokens();
    Ep16Receiver<L> payload{io, w, epoch, uint64_t(ctx.view.local_ptr()) + mem.recv, ctx.view.rank, mem.bs, range.begin};
    // Bounded task waves retain the new receiver/epoch protocol while H=8192
    // and larger capacities avoid a capacity-sized UB metadata allocation.
    for (uint32_t first = 0U; first < range.tasks; first += Workspace::maxTasks) {
        const uint32_t count = range.tasks - first < Workspace::maxTasks ? range.tasks - first : Workspace::maxTasks;
        payload.beginRow = range.begin + first;
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0); asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        Ep16BuildReceiveSlotsVF<L>(reinterpret_cast<__ubuf__ uint32_t*>(w + Workspace::prefix),
                                            reinterpret_cast<__ubuf__ uint32_t*>(w + Workspace::taskSlots),
                                            payload.beginRow, count, mem.bs);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        Ep16ReceiveReadyPackets<L>(payload, payload.beginRow, count);
    }
    io.Finish();
}

// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
// 唯一 EP16 入口：固定角色分工，管理本核 UB 与 epoch 收尾。
template <uint32_t Capacity, uint32_t UbBytes, uint32_t HiddenElems, uint32_t Topk, uint32_t Experts, Ep16InputMode Mode>
__aicore__ inline void RunEp16Dispatch(DispatchContext& ctx)
{
    using L = Ep16Layout<HiddenElems, Capacity, Experts, Topk, Mode>;
    static_assert(L::ReceiverWorkspace::bytes + kEp16VectorEpochBytes <= UbBytes, "EP16 receiver UB capacity");
    static_assert(L::kLocalWorkspaceBytes + kEp16VectorEpochBytes <= UbBytes, "EP16 sender UB capacity");
    const uint32_t core = ctx.core.index, rank = ctx.view.rank;
    const typename L::BankLayout mem(ctx.num_tokens, uint32_t(ctx.window_offset / kWindowBytes));
    const uint32_t bytes = IsSender(core) ? L::kLocalWorkspaceBytes : L::ReceiverWorkspace::bytes;
    auto* w = reinterpret_cast<__ubuf__ uint8_t*>(0U);
    Ep16VectorEpoch epoch(w + bytes);
    const uint64_t local = uint64_t(ctx.view.local_ptr());
    const uint64_t epochAddress = local + core * 512U + kEpochOffset;
    epoch.Begin(epochAddress);
    epoch.Ep16Prepare();
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    // This protocol refuses epoch exhaustion instead of reusing an old identity.
    EP_DEVICE_ASSERT(*reinterpret_cast<__ubuf__ uint32_t*>(w + bytes) != UINT32_MAX);
    if (IsSender(core)) {
        const LocalSenderLaunchArgs args{uint64_t(ctx.expert_ids),
                                         uint64_t(ctx.x),
                                         uint64_t(ctx.input_scales),
                                         uint64_t(ctx.expert_scales),
                                         uint64_t(ctx.view.peer_words),
                                         rank,
                                         mem.bs};
        Ep16SendPackets<L>(args, core, mem, w, epoch);
    } else {
        if (core < kCountProducerEnd) {
            Ep16PublishCounts<L>(ctx, core, mem, w, epoch);
        } else if (core < kCountRelayEnd) {
            Ep16ForwardCounts<L>(ctx, core, mem, w, epoch);
        }
        Ep16ReceivePackets<L>(ctx, core, mem, w, epoch);
    }
    // 轮末排空本核 IO，再持久化 epoch；不引入跨核或跨 rank 屏障。
    epoch.Join();
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(epochAddress), reinterpret_cast<__ubuf__ uint8_t*>(epoch.Values()), 1U, 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, (32U) + (0U), uint32_t(math::align(32U, 32U)) + (0U));
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0); asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    epoch.ReleaseJoin();
    if (IsSender(core)) epoch.ReleaseInput();
}

}  // namespace deep_ep
