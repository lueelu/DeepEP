// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>
#include <c_api/asc_simd.h>

// Non-template calls so the build can check each API family against the installed SDK.
namespace MegaMoeImpl::Direct96 {
#ifdef DEEPEP_EP32_CUBE3510
using F8 = fp8_e4m3fn_t;

__aicore__ inline void LoadA(__cbuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t m, bool up, uint32_t k)
{
    // Source distances are bytes. NZ matrix distances are 32-byte blocks.
    asc_set_gm2l1_nz_para(up ? 1 : 2, 1, 48, up ? 0 : 128 * 48 / 32);
    asc_copy_gm2l1_nd2nz(dst, src, up ? k : 128U, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                         m, up ? 256 : 128, up ? 0 : 128 * m, false);
}

__aicore__ inline void LoadPairs(__cbuf__ uint16_t* dst, __gm__ uint16_t* src, uint32_t m, uint32_t pairs, bool up, uint32_t k)
{
    asc_set_gm2l1_nz_para(1, 1, 16, 0);
    constexpr auto cache = asc_load_l2_cache_mode::NORMAL_LAST_VICTIM;
    if (up) asc_copy_gm2l1_dn2nz(dst, src, k / 32U, cache, pairs, m, 0, false);
    else asc_copy_gm2l1_nd2nz(dst, src, 2 * m, cache, pairs, m, 0, false);
}

__aicore__ inline void LoadLeft(__ca__ F8* a, __cbuf__ F8* src, uint32_t blocks)
{
    asc_copy_l12l0a(a, src, 0, 0, blocks, 8, 3, blocks);
}

__aicore__ inline void LoadRight(__cb__ F8* b, __cbuf__ F8* src, __cbuf__ void* mx,
                                 uint32_t x, uint32_t y, uint32_t stride)
{
    asc_copy_l12l0b(b, src, x, 0, 8, 8, 16, 8);
    load_cbuf_to_cb_mx(reinterpret_cast<uintptr_t>(b) / 16U, mx, x, y, 8, 4, stride, 4);
}

__aicore__ inline void Multiply(__cc__ float* c, __ca__ F8* a, __cb__ F8* b, uint32_t aligned, bool first, bool last)
{
    asc_mmad_mx(c, a, b, aligned, 256, 128,
                last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, true, false, first);
}
#endif

#ifdef DEEPEP_EP32_FIX3510
// Cube::Begin owns QUANT_PRE. Only NZ conversion and the destination change per half.
__aicore__ inline void StoreHalf(__cc__ float* acc, __gm__ bfloat16_t* gm, __ubuf__ bfloat16_t* ub,
                                 uint32_t m, uint32_t pitch, uint32_t stride, uint32_t column, bool direct)
{
    constexpr auto update = asc_unit_flag_mode::ENABLE_UPDATE;
    constexpr auto quant = asc_quant_mode::QF322BF16_PRE;
    asc_set_l0c_copy_nz_para(1, 0, 0);
    if (direct)
        asc_copy_l0c2ub(ub + column, acc, 128, m, 256, pitch, 1, asc_dual_dst_mode::DUAL_DST_DISABLE,
                        update, quant, asc_relu_pre_mode::NONE, false, true, false, false);
    else
        asc_copy_l0c2gm(gm + column, acc, 128, m, stride, pitch, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        update, quant, asc_relu_pre_mode::NONE, false, true, false, false);
}
#endif

#ifdef DEEPEP_EP32_MX3510
__aicore__ inline void StreamMX(__ubuf__ uint8_t* codes, __ubuf__ uint8_t* decoded, __gm__ uint8_t* src,
                               uint32_t steps, bool raw, bool narrow)
{
    constexpr auto cache = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    if (!narrow) {
        const uint32_t bytes = steps * (raw ? 2048U : 1024U);
        asc_copy_gm2ub_align(raw ? decoded : codes, src, 1, bytes, 0, 0, false, cache, bytes, bytes);
        return;
    }
    // Narrow codes occupy the first KiB of each K512 pair. Strides are start-to-start bytes.
    const uint16_t pairs = steps / 2U;
    if (pairs) asc_copy_gm2ub_align(codes, src, pairs, 1024, 0, 0, false, cache, 2048, 1024);
    if (steps & 1U)
        asc_copy_gm2ub_align(codes + pairs * 1024U, src + pairs * 2048U, 1, 512, 0, 0, false, cache, 512, 512);
}

__aicore__ inline void PublishMX(__cbuf__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t steps)
{
    asc_copy_ub2l1(dst, src, 1, static_cast<uint16_t>(steps * 64U), 0, 0);
}
#endif

#ifdef DEEPEP_EP32_VEC3510
__aicore__ inline void StreamW(__ubuf__ uint8_t* dst, __gm__ uint8_t* src)
{
    asc_copy_gm2ub_align(dst, src, 1, 32768, 0, 0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, 32768, 32768);
}

__aicore__ inline void PublishW(__cbuf__ uint8_t* dst, __ubuf__ uint8_t* src)
{
    asc_copy_ub2l1(dst, src, 8, 256, 0, 0);
}

__aicore__ inline void StoreRow(__gm__ int8_t* dst, __ubuf__ int8_t* src, uint32_t bytes,
                                asc_store_l2_cache_mode cache)
{
    asc_copy_ub2gm_align(dst, src, 1, bytes, cache, bytes, bytes);
}

// DeepGEMM-Ascend fd5d22d8 uses kWriteThroughShare for reusable local inputs.
// CANN 9.2 forwards this encoding without naming it in the C API enum.
#if defined(DEEPEP_EP32_PROBE_STORE12) || \
    (defined(DEEPEP_EP32_NATIVE) && defined(__DAV_C310_VEC__) && defined(DEEPEP_EP32_STORE12))
constexpr auto localInputCache = static_cast<asc_store_l2_cache_mode>(12);
#else
constexpr auto localInputCache = asc_store_l2_cache_mode::NORMAL_LAST_VICTIM;
#endif

__aicore__ inline void StorePanel(__gm__ int8_t* data, __gm__ int8_t* scales, __ubuf__ int8_t* src,
                                  __ubuf__ int8_t* pairs, uint32_t m)
{
    StoreRow(data, src, m * 128U, localInputCache);
    asc_copy_ub2gm_align(scales, pairs, 2, 2U * m, localInputCache, 2U * m, m > 64U ? 256U : 128U);
}
#endif
}  // namespace MegaMoeImpl::Direct96
