#pragma once

#include "kernel_operator.h"
#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"

namespace MegaMoeImpl {
#ifdef DEEPEP_EP32_INT64_IDS
// Narrow valid expert IDs inside the existing AIV stage. Rail packets always contain 32-bit words.
template <bool Pack>
__simd_vf__ inline void NarrowRouteIdsVF(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* raw, uint32_t count)
{
    using namespace AscendC::Reg;
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(uint32_t);
    RegTensor<int32_t> index;
    Arange(index, 0);
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
    Muls(index, index, 2, full);
    const uint32_t width = Pack ? RAIL_PACKET_DATA_WORDS : count;
    for (uint32_t base = 0, out = 0; base < count; base += width, out += width + (Pack ? 1U : 0U)) {
        const uint32_t n = count - base < width ? count - base : width;
        for (uint32_t i = 0; i < n; i += lanes) {
            uint32_t left = n - i;
            auto active = UpdateMask<uint32_t>(left);
            RegTensor<uint32_t> offsets, ids;
            Adds(offsets, reinterpret_cast<RegTensor<uint32_t>&>(index), 2U * (base + i), active);
            Gather(ids, raw, offsets, active);
            RegTensor<uint32_t> high, invalid;
            Gather(high, raw + 1, offsets, active);
            MaskReg valid;
            Compares<uint32_t, AscendC::CMPMODE::EQ>(valid, high, 0U, active);
            Duplicate(invalid, 0xffffffffU, full);
            Select(ids, ids, invalid, valid);
            StoreAlign(dst + out + i, ids, active);
        }
    }
}

template <bool Pack = false>
__aicore__ inline void LoadWideRouteIds(AscendC::LocalTensor<int32_t> dst, AscendC::LocalTensor<int32_t> raw,
                                        GM_ADDR source, uint32_t start, uint32_t count)
{
    using namespace AscendC;
    if (count == 0) return;
    GlobalTensor<int32_t> words;
    words.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(source) + 2U * start);
    DataCopyPad(raw, words, {1U, count * 8U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
    SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
    asc_vf_call<NarrowRouteIdsVF<Pack>>(reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ uint32_t*>(raw.GetPhyAddr()), count);
    SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID2>();
    SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
}
#endif

// One vector lane per token. The unsigned subtraction also rejects negative and out-of-range IDs.
template <bool Compact>
__simd_vf__ inline void RouteHostMasksVF(__ubuf__ uint32_t* ids, __ubuf__ uint32_t* masks, __ubuf__ int32_t* tokens,
                                         __ubuf__ int32_t* count, uint32_t rows, uint32_t topK, uint32_t first,
                                         uint32_t width, uint32_t multiplier, uint32_t shiftBits)
{
    using namespace AscendC::Reg;
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(uint32_t);
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
#ifndef DEEPEP_EP32_NATIVE
    RegTensor<int32_t> totals, one;
    Duplicate(totals, 0, full);
    Duplicate(one, 1, full);
    UnalignRegForStore stream;
    if constexpr (Compact) ClearSpr<SpecialPurposeReg::AR>();
#endif
    for (uint32_t base = 0; base < rows; base += lanes) {
        uint32_t left = rows - base;
        auto active = UpdateMask<uint32_t>(left);
        RegTensor<int32_t> index, offsets;
        Arange(index, static_cast<int32_t>(base));
        Muls(offsets, index, static_cast<int32_t>(topK), full);
        RegTensor<uint32_t> mask, localMask, value, bit;
        RegTensor<uint32_t> latest, zero, shift;
        if constexpr (Compact) {
            Duplicate(latest, 0U, full);
            Duplicate(zero, 0U, full);
            Duplicate(shift, shiftBits, full);
        }
        Duplicate(mask, 0U, full);
        if constexpr (!Compact) Duplicate(localMask, 0U, full);
        for (uint32_t k = 0; k < topK; ++k) {
            Gather(value, ids + k, reinterpret_cast<RegTensor<uint32_t>&>(offsets), active);
            Duplicate(bit, 1U << k, full);
            if constexpr (!Compact) {
                RegTensor<uint32_t> localId;
                Adds(localId, value, 0U - (width - first), active);
                MaskReg local;
                Compares<uint32_t, AscendC::CMPMODE::LT>(local, localId, width, active);
                Add<uint32_t, MaskMergeMode::MERGING>(localMask, localMask, bit, local);
            }
            Adds(value, value, 0U - first, active);
            MaskReg match;
            Compares<uint32_t, AscendC::CMPMODE::LT>(match, value, width, active);
            Add<uint32_t, MaskMergeMode::MERGING>(mask, mask, bit, match);
            if constexpr (Compact) {
                // Filter masked and foreign IDs before reciprocal division. Keep all 32 TopK bits.
                RegTensor<uint32_t> q;
                Select(value, value, zero, match);
                Muls(q, value, multiplier, active);
                ShiftRight(q, q, reinterpret_cast<RegTensor<int32_t>&>(shift), active);
                Muls(q, q, width / 16U, active);
                Sub(value, value, q, active);
                AscendC::Reg::Max(latest, latest, value, active);
            }
        }
        if constexpr (Compact) {
#ifdef DEEPEP_EP32_NATIVE
            // Scalar compaction reads one word per token for narrow TopK.
            if (topK <= 8U) {
                Muls(latest, latest, 256U, active);
                Add(mask, mask, latest, active);
            } else {
                StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(tokens) + base, latest, active);
            }
#else
            MaskReg selected;
            Compares<uint32_t, AscendC::CMPMODE::NE>(selected, mask, 0U, active);
            Muls(latest, latest, 65536U, active);
            Add(index, index, reinterpret_cast<RegTensor<int32_t>&>(latest), active);
            RegTensor<int32_t> packed;
            GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(packed, index, selected);
            StoreUnAlign(tokens, packed, stream);
            Add<int32_t, MaskMergeMode::MERGING>(totals, totals, one, selected);
#endif
        } else {
            StoreAlign(masks + (rows + 7U) / 8U * 8U + base, localMask, active);
        }
        StoreAlign(masks + base, mask, active);
    }
#ifndef DEEPEP_EP32_NATIVE
    if constexpr (Compact) {
        StoreUnAlignPost(tokens, stream);
        RegTensor<int32_t> sum;
        Reduce<ReduceType::SUM>(sum, totals, full);
        UnalignRegForStore out;
        StoreUnAlign<int32_t, PostLiteral::POST_MODE_UPDATE>(count, sum, out, 1U);
        StoreUnAlignPost(count, out, 0);
    }
#endif
}

}  // namespace MegaMoeImpl
