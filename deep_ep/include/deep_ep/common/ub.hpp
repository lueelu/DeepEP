// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

#include <kernels/common/ep_packet_receive_layout.h>
#include <deep_ep/layout/ep/token.hpp>

#include <c_api/asc_memory_vector.h>
#include <c_api/asc_simd.h>
#include <c_api/spr/spr.h>
#include <c_api/sys_var/sys_var.h>

namespace PacketReceiveLayout = DispatchDedup::PacketReceiveLayout;

// Vector and packet helpers only. Address arithmetic uses deep_ep::math and
// copies use the asc_* APIs, as in DeepEP-Ascend.
namespace deep_ep {
namespace ub {
__simd_vf__ inline void FillBytes(__ubuf__ uint8_t* dst, uint8_t value, uint32_t bytes)
{
    vector_uint8_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b8(PAT_ALL));
    for (uint32_t offset = 0, remaining = bytes; offset < bytes; offset += 256U)
        asc_storealign(dst + offset, values, asc_update_mask_b8(remaining));
}

__simd_vf__ inline void FillWords(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words)
{
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

__simd_vf__ inline void FillPacketFlags(__ubuf__ uint8_t* packet, uint32_t blocks)
{
    vector_uint32_t ones;
    asc_duplicate_scalar(ones, 0x3f800000U, asc_create_mask_b32(PAT_ALL));
    for (uint32_t block = 0; block < blocks; ++block) {
        uint32_t words = 8U;
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(packet + block * 512U + 480U), ones,
                       asc_update_mask_b32(words));
    }
}

// Preserve the original 480B payload blocks and preinitialized 32B wire flags.
__simd_vf__ inline void PackPayload(__ubuf__ uint8_t* wire, __ubuf__ uint8_t* payload, uint32_t blocks)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint32_t block = 0; block < blocks; ++block) {
        vector_uint32_t first, last;
        auto* input = reinterpret_cast<__ubuf__ uint32_t*>(payload + block * 480U);
        auto* output = reinterpret_cast<__ubuf__ uint32_t*>(wire + block * 512U);
        asc_loadalign(first, input);
        asc_loadalign(last, input + 64U);
        asc_storealign(output, first, all);
        uint32_t words = 56U;
        asc_storealign(output + 64U, last, asc_update_mask_b32(words));
    }
}

__simd_vf__ inline void SetPacketMarker(__ubuf__ uint8_t* wire, float value)
{
    vector_float marker;
    const auto all = asc_create_mask_b32(PAT_ALL);
    asc_duplicate_scalar(marker, value, all);
    uint32_t one = 1U;
    asc_storealign(reinterpret_cast<__ubuf__ float*>(wire + PacketReceiveLayout::kMarkerOffset), marker,
                   asc_update_mask_b32(one));
}

__simd_vf__ inline void FillPrequantPadding(__ubuf__ uint8_t* input, LlPrequantPadding padding)
{
    vector_uint8_t zeros;
    const auto all = asc_create_mask_b8(PAT_ALL);
    asc_duplicate_scalar(zeros, 0U, all);
    for (uint32_t offset = 0, remaining = padding.inputBytes; offset < padding.inputBytes; offset += 256U)
        asc_storealign(input + padding.inputOffset + offset, zeros, asc_update_mask_b8(remaining));
    if (padding.tailBlockMask) {
        vector_uint32_t wordZeros;
        asc_duplicate_scalar(wordZeros, 0U, asc_create_mask_b32(PAT_ALL));
        // The mask clears a suffix of eight words in this one 32B block.
        vector_int32_t indices = asc_arange(0);
        uint32_t first = 0U;
        while (!(padding.tailBlockMask & (1U << first))) ++first;
        uint32_t words = 8U;
        const auto active = asc_update_mask_b32(words);
        const auto suffix = asc_ge_scalar(indices, int32_t(first), active);
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(input + padding.tailBlockOffset), wordZeros, suffix);
    }
    for (uint32_t offset = 0, remaining = padding.tailBytes; offset < padding.tailBytes; offset += 256U)
        asc_storealign(input + padding.tailOffset + offset, zeros, asc_update_mask_b8(remaining));
}

// Compute the same original-route q without FP32 subnormal count arithmetic.
// The caller retains the first-token special case and waits V_S before reading.
__simd_vf__ inline void RoutePrefixCount(__ubuf__ uint32_t* result, __ubuf__ int32_t* routes, uint32_t words,
                                         int32_t expert)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    vector_uint32_t total;
    asc_duplicate_scalar(total, 0U, all);
    for (uint32_t offset = 0, remaining = words; offset < words; offset += 64U) {
        vector_int32_t ids;
        vector_uint32_t matches, part;
        asc_loadalign(ids, routes + offset);
        const auto active = asc_update_mask_b32(remaining);
        const auto equal = asc_eq_scalar(ids, expert, active);
        asc_duplicate_scalar(matches, 0U, all);
        asc_duplicate_scalar_merge(matches, 1U, equal);
        asc_reduce_sum(part, matches, active);
        asc_add(total, total, part, one);
    }
    asc_storealign(result, total, one);
}

// Eight independent route prefixes, published with one V->S handoff. Experts
// are scalar arguments; result slots are 32B aligned like RoutePrefixCount.
__simd_vf__ inline void RoutePrefixCounts8(__ubuf__ uint32_t* results, __ubuf__ int32_t* routes, uint32_t first,
                                           int32_t e0, int32_t e1, int32_t e2, int32_t e3, int32_t e4, int32_t e5,
                                           int32_t e6, int32_t e7)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    for (uint32_t k = 0U; k < 8U; ++k) {
        const int32_t expert = k == 0U   ? e0
                               : k == 1U ? e1
                               : k == 2U ? e2
                               : k == 3U ? e3
                               : k == 4U ? e4
                               : k == 5U ? e5
                               : k == 6U ? e6
                                         : e7;
        vector_uint32_t total;
        asc_duplicate_scalar(total, 0U, all);
        const uint32_t words = first + k;
        for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U) {
            vector_int32_t ids;
            vector_uint32_t matches, part;
            asc_loadalign(ids, routes + offset);
            const auto active = asc_update_mask_b32(remaining);
            const auto equal = asc_eq_scalar(ids, expert, active);
            asc_duplicate_scalar(matches, 0U, all);
            asc_duplicate_scalar_merge(matches, 1U, equal);
            asc_reduce_sum(part, matches, active);
            asc_add(total, total, part, one);
        }
        asc_storealign(results + k * 8U, total, one);
    }
}

// Each packet has an independent row; never combine flags from different packets.
__simd_vf__ inline void SumPacketFlags(__ubuf__ float* results, __ubuf__ float* flags, uint32_t rows,
                                       uint32_t wordsPerRow)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    for (uint32_t row = 0; row < rows; ++row) {
        vector_float total;
        asc_duplicate_scalar(total, 0.0f, all);
        for (uint32_t offset = 0, remaining = wordsPerRow; offset < wordsPerRow; offset += 64U) {
            vector_float input, part;
            asc_loadalign(input, flags + row * wordsPerRow + offset);
            asc_reduce_sum(part, input, asc_update_mask_b32(remaining));
            asc_add(total, total, part, one);
        }
        // Every output uses a 32B aligned slot; Scalar reads results[row * 8].
        asc_storealign(results + row * 8U, total, one);
    }
}
}  // namespace ub

// Count operations use physical UB addresses. Offset zero is a valid address.
namespace count_ub {
template <pipe_t From, pipe_t To>
__aicore__ inline void Sync(event_t id = EVENT_ID0)
{
    asc_sync_notify(From, To, id);
    asc_sync_wait(From, To, id);
}

template <class T>
__aicore__ inline __ubuf__ T* Ub(uint32_t bytes)
{
    return reinterpret_cast<__ubuf__ T*>(uint64_t(bytes));
}

__aicore__ inline void Load(__ubuf__ void* dst, __gm__ void* src, uint32_t bytes, uint32_t bursts = 1U,
                            uint64_t gmGap = 0U)
{
    // align_v2 takes byte pitches between burst starts, including the copied
    // bytes. A zero UB pitch would overwrite the first burst repeatedly.
    const uint32_t ubPitch = (bytes + 31U) / 32U * 32U;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src), bursts,
                         bytes, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes + gmGap, ubPitch);
}

__aicore__ inline void Store(__gm__ void* dst, __ubuf__ void* src, uint32_t bytes, uint32_t bursts = 1U,
                             uint64_t gmGap = 0U, bool uncached = false)
{
    const uint32_t ubPitch = (bytes + 31U) / 32U * 32U;
    asc_copy_ub2gm_align(
        reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src), bursts, bytes,
        uncached ? asc_store_l2_cache_mode::NOTALLOC_CLEAN : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        bytes + gmGap, ubPitch);
}

__simd_vf__ inline void Fill(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words)
{
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t i = 0, remaining = words; i < words; i += 64U)
        asc_storealign(dst + i, values, asc_update_mask_b32(remaining));
}

// Write only word zero of each 32B record. Other words remain untouched.
__simd_vf__ inline void RecordReady(__ubuf__ uint32_t* dst, uint32_t value, uint32_t records)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0), sevens;
    asc_duplicate_scalar(sevens, int32_t(7), all);
    asc_and(lane, lane, sevens, all);
    const auto first = asc_eq_scalar(lane, 0, all);
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, all);
    for (uint32_t i = 0, remaining = records * 8U; i < records * 8U; i += 64U)
        asc_storealign(dst + i, values, asc_and(first, asc_update_mask_b32(remaining), all));
}

// Register gather indices are element indices in [0,63]. Only active record
// lanes are stored; a padded 256B source load handles the final eight records.
__simd_vf__ inline void GatherWords(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t records, int32_t word)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t index = asc_arange(0), sevens;
    asc_duplicate_scalar(sevens, int32_t(7), all);
    asc_and(index, index, sevens, all);
    asc_mul_scalar(index, index, 8, all);
    asc_add_scalar(index, index, word, all);
    for (uint32_t i = 0; i < records; i += 8U) {
        vector_uint32_t input, output;
        asc_loadalign(input, src + i * 8U);
        asc_gather(output, input, (vector_uint32_t&)index);
        uint32_t active = records - i < 8U ? records - i : 8U;
        asc_storealign(dst + i, output, asc_update_mask_b32(active));
    }
}

// Extract two words from each 32B record with one load per eight-record group.
// Smooth count uses this to read C (word 1) and Q (word 2) together instead of
// loading the same record group twice through two single-field calls.
__simd_vf__ inline void GatherWords2(__ubuf__ uint32_t* dstA, __ubuf__ uint32_t* dstB, __ubuf__ uint32_t* src,
                                     uint32_t records, int32_t wordA, int32_t wordB)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t index = asc_arange(0), sevens;
    asc_duplicate_scalar(sevens, int32_t(7), all);
    asc_and(index, index, sevens, all);
    asc_mul_scalar(index, index, 8, all);
    vector_int32_t indexA, indexB;
    asc_add_scalar(indexA, index, wordA, all);
    asc_add_scalar(indexB, index, wordB, all);
    for (uint32_t i = 0; i < records; i += 8U) {
        vector_uint32_t input, outA, outB;
        asc_loadalign(input, src + i * 8U);
        asc_gather(outA, input, (vector_uint32_t&)indexA);
        asc_gather(outB, input, (vector_uint32_t&)indexB);
        uint32_t active = records - i < 8U ? records - i : 8U;
        const auto mask = asc_update_mask_b32(active);
        asc_storealign(dstA + i, outA, mask);
        asc_storealign(dstB + i, outB, mask);
    }
}

template <bool Floating>
__simd_vf__ inline void Sum(__ubuf__ uint32_t* out, __ubuf__ uint32_t* src, uint32_t words)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    vector_uint32_t total;
    asc_duplicate_scalar(total, 0U, all);
    for (uint32_t i = 0, remaining = words; i < words; i += 64U) {
        vector_uint32_t input, part;
        asc_loadalign(input, src + i);
        const auto mask = asc_update_mask_b32(remaining);
        if constexpr (Floating) {
            asc_reduce_sum((vector_float&)part, (vector_float&)input, mask);
            asc_add((vector_float&)total, (vector_float&)total, (vector_float&)part, one);
        } else {
            asc_reduce_sum(part, input, mask);
            asc_add(total, total, part, one);
        }
    }
    asc_storealign(out, total, one);
}
}  // namespace count_ub

// EP16 BS1 compact count helpers. Each source publishes one 64B route record
// per target rank: two 32B blocks, four expert ids followed by ready=1. They
// only run on the eight logical receive cores and stay in the count UB map.
namespace ub {
constexpr uint32_t kCompactSourceRecords = 16U;
constexpr uint32_t kCompactRecordBytes = 64U;
constexpr uint32_t kCompactReadyWord = 4U;

// Count how many of the 32 independent ready words (16 sources x two 32B
// blocks) equal the INT32 value 1. Four 256B snapshot loads gather eight ready
// words each, compare exactly and reduce to one count written to `out` lane 0;
// Scalar then decides whether the snapshot is complete.
__simd_vf__ inline void CompactReadyCount(__ubuf__ uint32_t* records, __ubuf__ uint32_t* out)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(0), index;
    asc_mul_scalar(index, lanes, 8, all);
    asc_add_scalar(index, index, 4, all);
    asc_min_scalar(index, index, 60, all);
    const auto activeEight = asc_lt_scalar(lanes, int32_t(8), all);
    vector_uint32_t total, part, matches;
    asc_duplicate_scalar(total, 0U, all);
    for (uint32_t chunk = 0; chunk < 4U; ++chunk) {
        vector_uint32_t words;
        vector_int32_t ready;
        asc_loadalign(words, records + chunk * 64U);
        asc_gather((vector_uint32_t&)ready, words, (vector_uint32_t&)index);
        const auto equal = asc_and(asc_eq_scalar(ready, int32_t(1), all), activeEight, all);
        asc_duplicate_scalar(matches, 0U, all);
        asc_duplicate_scalar_merge(matches, 1U, equal);
        asc_reduce_sum(part, matches, all);
        asc_add(total, total, part, all);
    }
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    asc_storealign(out, total, one);
}

// Decode 16x8 routes to expert-major record ids (localExpert*16 + source) on
// Vector. Each 256B chunk covers four sources; a gather takes the 32 route
// words into lanes 0..31, the rank's expert window is checked in registers and
// the 32 results are stored as one masked write. Invalid routes become -1.
__simd_vf__ inline void MapCompactRoutes(__ubuf__ uint32_t* records, uint32_t rank, uint32_t localExperts,
                                         __ubuf__ uint32_t* ids)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(0), oneVec, zeroVec, seven, group, inner, index, tmp, minusOne;
    asc_duplicate_scalar(oneVec, int32_t(1), all);
    asc_duplicate_scalar(zeroVec, int32_t(0), all);
    asc_duplicate_scalar(seven, int32_t(7), all);
    asc_mul_scalar(minusOne, oneVec, int32_t(-1), all);
    // group = lane / 8 for lanes 0..31; inner = lane % 8.
    asc_select(group, oneVec, zeroVec, asc_ge_scalar(lanes, int32_t(8), all));
    asc_select(tmp, oneVec, zeroVec, asc_ge_scalar(lanes, int32_t(16), all));
    asc_add(group, group, tmp, all);
    asc_select(tmp, oneVec, zeroVec, asc_ge_scalar(lanes, int32_t(24), all));
    asc_add(group, group, tmp, all);
    asc_and(inner, lanes, seven, all);
    // Route word = group*16 + inner + (inner >= 4 ? 4 : 0).
    asc_mul_scalar(index, group, 16, all);
    asc_add(index, index, inner, all);
    asc_select(tmp, oneVec, zeroVec, asc_ge_scalar(inner, int32_t(4), all));
    asc_mul_scalar(tmp, tmp, int32_t(4), all);
    asc_add(index, index, tmp, all);
    asc_min_scalar(index, index, int32_t(63), all);
    const int32_t lower = int32_t(rank * localExperts);
    const int32_t upper = lower + int32_t(localExperts);
    for (uint32_t chunk = 0; chunk < 4U; ++chunk) {
        vector_int32_t words, expert, local, record, mapped;
        asc_loadalign((vector_uint32_t&)words, records + chunk * 64U);
        asc_gather((vector_uint32_t&)expert, (vector_uint32_t&)words, (vector_uint32_t&)index);
        const auto inRange = asc_and(asc_ge_scalar(expert, lower, all), asc_lt_scalar(expert, upper, all), all);
        asc_add_scalar(local, expert, -lower, all);
        asc_mul_scalar(record, local, 16, all);
        asc_add_scalar(record, record, int32_t(chunk * 4U), all);
        asc_add(record, record, group, all);
        asc_select(mapped, record, minusOne, inRange);
        uint32_t active = 32U;
        const auto m32 = asc_update_mask_b32(active);
        asc_storealign(ids + chunk * 32U, (vector_uint32_t&)mapped, m32);
    }
}

// Inclusive 64-lane integer prefix inside one register: log-step gather adds at
// distances 1..32; lanes before the interval start do not join each add.
__simd_callee__ inline void InclusiveScanVector(vector_int32_t& value)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(0), zero;
    asc_duplicate_scalar(zero, int32_t(0), all);
    for (uint32_t distance = 1U; distance < 64U; distance <<= 1U) {
        vector_int32_t index, shifted, add;
        asc_add_scalar(index, lanes, -int32_t(distance), all);
        asc_max_scalar(index, index, int32_t(0), all);
        asc_gather((vector_uint32_t&)shifted, (vector_uint32_t&)value, (vector_uint32_t&)index);
        const auto active = asc_ge_scalar(lanes, int32_t(distance), all);
        asc_select(add, shifted, zero, active);
        asc_add(value, value, add, all);
    }
}

// Sixteen source-owned 512B frames contain forty INT32 expert counts each.
// Gather four experts at a time in public expert/source order, then scan the
// resulting 64 lanes. UB gather indices are UINT32 element offsets; no frame
// padding or generation words enter the prefix.
__simd_vf__ inline void SmallCountPrefix640(__ubuf__ uint32_t* frames, __ubuf__ int32_t* prefix)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(0), fifteen, sourceLane, expertLane;
    vector_int32_t one, zero, add, pick, carry, tail;
    asc_duplicate_scalar(fifteen, int32_t(15), all);
    asc_and(sourceLane, lanes, fifteen, all);
    asc_duplicate_scalar(one, int32_t(1), all);
    asc_duplicate_scalar(zero, int32_t(0), all);
    asc_duplicate_scalar(expertLane, int32_t(0), all);
    for (uint32_t boundary = 16U; boundary < 64U; boundary += 16U) {
        asc_select(add, one, zero, asc_ge_scalar(lanes, int32_t(boundary), all));
        asc_add(expertLane, expertLane, add, all);
    }
    asc_duplicate_scalar(carry, int32_t(0), all);
    asc_duplicate_scalar(tail, int32_t(63), all);
    const auto firstLane = asc_eq_scalar(lanes, int32_t(0), all);
    for (uint32_t shift = 0U; shift < 7U; ++shift) asc_add(sourceLane, sourceLane, sourceLane, all);
    asc_add(expertLane, sourceLane, expertLane, all);
    for (uint32_t group = 0U; group < 10U; ++group) {
        vector_int32_t mixed;
        asc_add_scalar(pick, expertLane, int32_t(group * 4U), all);
        asc_gather(mixed, reinterpret_cast<__ubuf__ int32_t*>(frames), (vector_uint32_t&)pick, all);
        asc_select(add, carry, zero, firstLane);
        asc_add(mixed, mixed, add, all);
        InclusiveScanVector(mixed);
        asc_storealign(prefix + group * 64U, mixed, all);
        asc_gather((vector_uint32_t&)carry, (vector_uint32_t&)mixed, (vector_uint32_t&)tail);
    }
}

// Map up to 64 contiguous rows through the EP16 expert/source prefix. Each
// active lane independently finds the first prefix strictly greater than its
// row; empty records and duplicate prefix values therefore retain their slots.
__simd_vf__ inline void SmallReceiveTasks640(__ubuf__ int32_t* prefix, __ubuf__ uint32_t* positions,
                                             __ubuf__ uint32_t* pending, uint32_t rank, uint32_t begin, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t remaining = count;
    const auto active = asc_update_mask_b32(remaining);
    vector_int32_t lanes = asc_arange(0), rows, low, high, zero;
    asc_add_scalar(rows, lanes, int32_t(begin), all);
    asc_duplicate_scalar(low, int32_t(0), all);
    asc_duplicate_scalar(high, int32_t(640), all);
    asc_duplicate_scalar(zero, int32_t(0), all);
    for (uint32_t step = 0U; step < 10U; ++step) {
        vector_int32_t middle, value, next;
        asc_add(middle, low, high, active);
        asc_shiftright_scalar(middle, middle, int16_t(1), active);
        asc_gather(value, prefix, (vector_uint32_t&)middle, active);
        vector_bool left;
        asc_gt(left, value, rows, active);
        asc_add_scalar(next, middle, int32_t(1), active);
        asc_select(low, low, next, left);
        asc_select(high, middle, high, left);
    }
    vector_int32_t previousIndex, previous, source, expert, fifteen, region, offset;
    asc_add_scalar(previousIndex, low, int32_t(-1), active);
    asc_max_scalar(previousIndex, previousIndex, int32_t(0), active);
    asc_gather(previous, prefix, (vector_uint32_t&)previousIndex, active);
    asc_select(previous, zero, previous, asc_eq_scalar(low, int32_t(0), active));
    asc_duplicate_scalar(fifteen, int32_t(15), all);
    asc_and(source, low, fifteen, active);
    asc_add_scalar(source, source, int32_t(rank), active);
    asc_and(source, source, fifteen, active);
    asc_shiftright_scalar(expert, low, int16_t(4), active);
    asc_shiftleft_scalar(region, source, int16_t(5), active);
    asc_shiftleft_scalar(offset, source, int16_t(3), active);
    asc_add(region, region, offset, active);
    asc_add(region, region, expert, active);
    asc_shiftleft_scalar(region, region, int16_t(8), active);
    asc_mul_scalar(previous, previous, int32_t(-1), active);
    asc_add(offset, rows, previous, active);
    asc_add(region, region, offset, active);
    asc_storealign(positions, (vector_uint32_t&)region, active);
    asc_storealign(pending, (vector_uint32_t&)lanes, active);
}

// One valid record: add one to each of the ten endpoint groups whose lane
// endpoint is >= the record id. The id is broadcast once by the caller.
__simd_callee__ inline void SparseAddRecord(vector_int32_t& a0, vector_int32_t& a1, vector_int32_t& a2,
                                            vector_int32_t& a3, vector_int32_t& a4, vector_int32_t& a5,
                                            vector_int32_t& a6, vector_int32_t& a7, vector_int32_t& a8,
                                            vector_int32_t& a9, vector_int32_t idMinusOne, vector_int32_t lanes,
                                            vector_int32_t oneVec, vector_int32_t zeroVec, vector_bool all)
{
    vector_bool reached;
    vector_int32_t ep, inc;
    asc_add_scalar(ep, lanes, int32_t(0), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a0, a0, inc, all);
    asc_add_scalar(ep, lanes, int32_t(64), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a1, a1, inc, all);
    asc_add_scalar(ep, lanes, int32_t(128), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a2, a2, inc, all);
    asc_add_scalar(ep, lanes, int32_t(192), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a3, a3, inc, all);
    asc_add_scalar(ep, lanes, int32_t(256), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a4, a4, inc, all);
    asc_add_scalar(ep, lanes, int32_t(320), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a5, a5, inc, all);
    asc_add_scalar(ep, lanes, int32_t(384), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a6, a6, inc, all);
    asc_add_scalar(ep, lanes, int32_t(448), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a7, a7, inc, all);
    asc_add_scalar(ep, lanes, int32_t(512), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a8, a8, inc, all);
    asc_add_scalar(ep, lanes, int32_t(576), all);
    asc_gt(reached, ep, idMinusOne, all);
    asc_select(inc, oneVec, zeroVec, reached);
    asc_add(a9, a9, inc, all);
}

// Sparse form: ten independent 64-lane accumulators hold endpoints 0..63 ...
// 576..639. Each valid record is broadcast once and updates all ten groups;
// duplicate ids are processed per occurrence. The ten registers are written
// out as the complete 640-entry inclusive prefix.
__simd_vf__ inline void SparsePrefix640(__ubuf__ uint32_t* groupA, uint32_t countA, __ubuf__ uint32_t* groupB,
                                        uint32_t countB, __ubuf__ int32_t* prefix, uint32_t experts)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(0), oneVec, zeroVec;
    asc_duplicate_scalar(oneVec, int32_t(1), all);
    asc_duplicate_scalar(zeroVec, int32_t(0), all);
    vector_int32_t a0, a1, a2, a3, a4, a5, a6, a7, a8, a9;
    asc_duplicate_scalar(a0, int32_t(0), all);
    asc_duplicate_scalar(a1, int32_t(0), all);
    asc_duplicate_scalar(a2, int32_t(0), all);
    asc_duplicate_scalar(a3, int32_t(0), all);
    asc_duplicate_scalar(a4, int32_t(0), all);
    asc_duplicate_scalar(a5, int32_t(0), all);
    asc_duplicate_scalar(a6, int32_t(0), all);
    asc_duplicate_scalar(a7, int32_t(0), all);
    asc_duplicate_scalar(a8, int32_t(0), all);
    asc_duplicate_scalar(a9, int32_t(0), all);
    vector_uint32_t idsA, idsB;
    asc_loadalign(idsA, groupA);
    asc_loadalign(idsB, groupB);
    vector_int32_t index, cand, idMinusOne;
    for (uint32_t i = 0; i < countA; ++i) {
        asc_duplicate_scalar(index, int32_t(i), all);
        asc_gather((vector_uint32_t&)cand, (vector_uint32_t&)idsA, (vector_uint32_t&)index);
        asc_add_scalar(idMinusOne, cand, int32_t(-1), all);
        SparseAddRecord(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, idMinusOne, lanes, oneVec, zeroVec, all);
    }
    for (uint32_t i = 0; i < countB; ++i) {
        asc_duplicate_scalar(index, int32_t(i), all);
        asc_gather((vector_uint32_t&)cand, (vector_uint32_t&)idsB, (vector_uint32_t&)index);
        asc_add_scalar(idMinusOne, cand, int32_t(-1), all);
        SparseAddRecord(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, idMinusOne, lanes, oneVec, zeroVec, all);
    }
    asc_storealign(prefix, a0, all);
    asc_storealign(prefix + 64U, a1, all);
    asc_storealign(prefix + 128U, a2, all);
    asc_storealign(prefix + 192U, a3, all);
    asc_storealign(prefix + 256U, a4, all);
    asc_storealign(prefix + 320U, a5, all);
    asc_storealign(prefix + 384U, a6, all);
    asc_storealign(prefix + 448U, a7, all);
    asc_storealign(prefix + 512U, a8, all);
    asc_storealign(prefix + 576U, a9, all);
    (void)experts;
}

// Dense form over the original 128 mapped records. The hardware histogram is
// byte-wise, so bin0 absorbs the three high zero bytes of every INT32 and is
// excluded. Each 64-record interval is counted in two 32-record id sub-ranges
// whose valid ids map to even bins 2..64; a low-half mask on words 1..32 then
// yields the INT32 counts without a 16-bit expand or a right shift. Every id
// sub-range accumulates BOTH source halves (records 0..63 and 64..127), since
// the source split and the id split are independent. A register inclusive scan
// with the previous carry writes the full prefix on Vector.
__simd_vf__ inline void HistogramPrefix640(__ubuf__ uint32_t* ids, __ubuf__ int32_t* prefix, uint32_t experts)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto all8 = asc_create_mask_b8(PAT_ALL);
    const auto all16 = asc_create_mask_b16(PAT_ALL);
    vector_int32_t lanes = asc_arange(0), oneVec, zeroVec, index63, lowMask;
    asc_duplicate_scalar(oneVec, int32_t(1), all);
    asc_duplicate_scalar(zeroVec, int32_t(0), all);
    asc_duplicate_scalar(index63, int32_t(63), all);
    asc_duplicate_scalar(lowMask, int32_t(0xFFFF), all);
    // Bins 2..64 occupy the low halves of 32-bit words 1..32 in each sub-range.
    vector_int32_t wordA, wordB;
    asc_add_scalar(wordA, lanes, int32_t(1), all);
    asc_min_scalar(wordA, wordA, int32_t(32), all);
    asc_add_scalar(wordB, lanes, int32_t(-31), all);
    asc_max_scalar(wordB, wordB, int32_t(0), all);
    asc_min_scalar(wordB, wordB, int32_t(32), all);
    const auto firstHalf = asc_lt_scalar(lanes, int32_t(32), all);
    vector_int32_t carry;
    asc_duplicate_scalar(carry, int32_t(0), all);
    for (uint32_t group = 0; group < experts / 64U; ++group) {
        // Source split: records 0..63 are sources 0..7, 64..127 are 8..15.
        vector_int32_t srcA, srcB;
        asc_loadalign((vector_uint32_t&)srcA, ids);
        asc_loadalign((vector_uint32_t&)srcB, ids + 64U);
        vector_uint16_t countsLow, countsHigh;
        asc_duplicate_scalar(countsLow, static_cast<uint16_t>(0), all16);
        asc_duplicate_scalar(countsHigh, static_cast<uint16_t>(0), all16);
        for (uint32_t sub = 0; sub < 2U; ++sub) {
            // Id sub-range: low half starts at the group origin, high at +32.
            const int32_t first = int32_t(group * 64U + sub * 32U);
            for (uint32_t src = 0; src < 2U; ++src) {
                // In-range ids map to even bins 2..64; lower and invalid values
                // clamp to odd bin 1, higher ones to odd bin 65.
                vector_int32_t bin;
                if (src == 0U)
                    asc_add_scalar(bin, srcA, -first, all);
                else
                    asc_add_scalar(bin, srcB, -first, all);
                asc_mul_scalar(bin, bin, 2, all);
                asc_add_scalar(bin, bin, 2, all);
                asc_max_scalar(bin, bin, int32_t(1), all);
                asc_min_scalar(bin, bin, int32_t(65), all);
                if (sub == 0U)
                    asc_frequency_histogram_bin0(countsLow, (vector_uint8_t&)bin, all8);
                else
                    asc_frequency_histogram_bin0(countsHigh, (vector_uint8_t&)bin, all8);
            }
        }
        vector_int32_t rawA, rawB, lowA, lowB, mixed, add;
        asc_gather((vector_uint32_t&)rawA, (vector_uint32_t&)countsLow, (vector_uint32_t&)wordA);
        asc_gather((vector_uint32_t&)rawB, (vector_uint32_t&)countsHigh, (vector_uint32_t&)wordB);
        asc_and(lowA, rawA, lowMask, all);
        asc_and(lowB, rawB, lowMask, all);
        asc_select(mixed, lowA, lowB, firstHalf);
        const auto laneZero = asc_eq_scalar(lanes, int32_t(0), all);
        asc_select(add, carry, zeroVec, laneZero);
        asc_add(mixed, mixed, add, all);
        InclusiveScanVector(mixed);
        asc_storealign(prefix + group * 64U, mixed, all);
        asc_gather((vector_uint32_t&)carry, (vector_uint32_t&)mixed, (vector_uint32_t&)index63);
    }
}

// Stable compaction of one 64-lane group with the hardware squeeze: valid ids
// (0..639) keep source order in the low lanes, invalid sentinels (-1) are
// dropped and the tail is zero-filled. The valid count comes from the integer
// mask reduction and is written as one UINT32 word.
__simd_vf__ inline void CompactGroup64(__ubuf__ uint32_t* ids, __ubuf__ uint32_t* out, __ubuf__ uint32_t* countOut)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t value, packed;
    asc_loadalign((vector_uint32_t&)value, ids);
    const auto valid = asc_ge_scalar(value, int32_t(0), all);
    asc_squeeze(packed, value, valid);
    asc_storealign(out, (vector_uint32_t&)packed, all);
    vector_uint32_t matches, part;
    asc_duplicate_scalar(matches, 0U, all);
    asc_duplicate_scalar_merge(matches, 1U, valid);
    asc_reduce_sum(part, matches, all);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    asc_storealign(countOut, part, one);
}

__aicore__ inline void CompactValidRecords(__ubuf__ uint32_t* ids, __ubuf__ uint32_t* compacted,
                                           __ubuf__ uint32_t* selectedCounts)
{
    CompactGroup64(ids, compacted, selectedCounts);
    CompactGroup64(ids + 64U, compacted + 64U, selectedCounts + 8U);
}

// 40 INT64 expert counts. One 64-record prefix group carries four expert
// endings at lanes 15/31/47/63; each ending differs from the preceding ending
// (previous group tail for the first). The four INT32 differences and four
// explicit zero high words form eight UINT32 lanes, stored as one aligned 32B
// Vector write into the existing expert_counts area. No scalar conversion and
// no 16-byte-stepped intermediate write remain.
__simd_vf__ inline void ExpertCountVectors(__ubuf__ int32_t* prefix, __ubuf__ uint32_t* counts, uint32_t experts)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lanes = asc_arange(0), oneVec, zeroVec, index63;
    asc_duplicate_scalar(oneVec, int32_t(1), all);
    asc_duplicate_scalar(zeroVec, int32_t(0), all);
    asc_duplicate_scalar(index63, int32_t(63), all);
    // Expert endings: lane*16+15 clamped to 63 -> lanes 0..3 hold 15/31/47/63.
    vector_int32_t pick, back, diffIdx, parity;
    asc_mul_scalar(pick, lanes, 16, all);
    asc_add_scalar(pick, pick, 15, all);
    asc_min_scalar(pick, pick, 63, all);
    asc_add_scalar(back, lanes, int32_t(-1), all);
    asc_max_scalar(back, back, int32_t(0), all);
    // Output word j (0..7) reads diff[j/2] clamped to 3.
    vector_int32_t add2, add4, add6;
    asc_select(add2, oneVec, zeroVec, asc_ge_scalar(lanes, int32_t(2), all));
    asc_select(add4, oneVec, zeroVec, asc_ge_scalar(lanes, int32_t(4), all));
    asc_select(add6, oneVec, zeroVec, asc_ge_scalar(lanes, int32_t(6), all));
    asc_duplicate_scalar(diffIdx, int32_t(0), all);
    asc_add(diffIdx, diffIdx, add2, all);
    asc_add(diffIdx, diffIdx, add4, all);
    asc_add(diffIdx, diffIdx, add6, all);
    asc_min_scalar(diffIdx, diffIdx, int32_t(3), all);
    asc_and(parity, lanes, oneVec, all);
    const auto odd = asc_ge_scalar(parity, int32_t(1), all);
    const auto laneZero = asc_eq_scalar(lanes, int32_t(0), all);
    vector_int32_t carry;
    asc_duplicate_scalar(carry, int32_t(0), all);
    for (uint32_t group = 0; group < experts / 64U; ++group) {
        vector_int32_t value, endings, previous, neg, diff, packed, words8;
        asc_loadalign(value, prefix + group * 64U);
        asc_gather((vector_uint32_t&)endings, (vector_uint32_t&)value, (vector_uint32_t&)pick);
        asc_gather((vector_uint32_t&)previous, (vector_uint32_t&)endings, (vector_uint32_t&)back);
        asc_select(previous, carry, previous, laneZero);
        asc_mul_scalar(neg, previous, int32_t(-1), all);
        asc_add(diff, endings, neg, all);
        asc_gather((vector_uint32_t&)packed, (vector_uint32_t&)diff, (vector_uint32_t&)diffIdx);
        asc_select(words8, zeroVec, packed, odd);
        uint32_t eight = 8U;
        const auto m8 = asc_update_mask_b32(eight);
        asc_storealign(counts + group * 8U, (vector_uint32_t&)words8, m8);
        asc_gather((vector_uint32_t&)carry, (vector_uint32_t&)value, (vector_uint32_t&)index63);
    }
}

__aicore__ inline void ExpertCounts40(__ubuf__ int32_t* prefix, __ubuf__ int64_t* counts, uint32_t localExperts,
                                      uint32_t sources)
{
    // Same storage: the explicit UINT32 view keeps the UB address space and
    // writes the low/high halves of the public INT64 results directly.
    ExpertCountVectors(prefix, reinterpret_cast<__ubuf__ uint32_t*>(counts), localExperts * sources);
}
}  // namespace ub

}  // namespace deep_ep
