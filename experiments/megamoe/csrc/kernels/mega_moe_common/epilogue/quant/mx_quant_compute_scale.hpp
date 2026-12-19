// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mx_quant_compute_scale.h
 * \brief MX 分组最大指数和 Scale 计算。
 */

#ifndef MEGA_MOE_ARCH35_MX_QUANT_COMPUTE_SCALE_H
#define MEGA_MOE_ARCH35_MX_QUANT_COMPUTE_SCALE_H

#if defined(__DAV_C310__)
#include "kernels/mega_moe_common/implementation_namespace.hpp"
#include "kernels/mega_moe_common/epilogue/quant/mx_quant_common.hpp"

namespace DEEPEP_MEGAMOE_IMPL_NAMESPACE {
namespace MxQuant {

__aicore__ inline void ComputeGroupMaxExp(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* maxExp, uint32_t dataCount,
                                          uint16_t dataLoopCount)
{
    int64_t inputElementCountPerLoop = DATA_ELEMENT_COUNT_PER_LOOP;
    int64_t scaleElementCountPerLoop = SCALE_ELEMENT_COUNT_PER_DATA_LOOP;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> inputReg0, inputReg1;
        AscendC::Reg::RegTensor<uint16_t> exponentReg0, exponentReg1;
        AscendC::Reg::RegTensor<uint16_t> exponentMaskReg, maxExponentReg;
        AscendC::Reg::Duplicate(exponentMaskReg, BF16_EXPONENT_MASK);
        AscendC::Reg::MaskReg dataMask0, dataMask1;
        AscendC::Reg::UnalignReg unalignReg;
        for (uint16_t loopIndex = 0; loopIndex < dataLoopCount; loopIndex++) {
            dataMask0 = AscendC::Reg::UpdateMask<bfloat16_t>(dataCount);
            // DINTLV_B16 每轮消费两个 BF16 寄存器，第二次调用必须保留以推进剩余计数。
            dataMask1 = AscendC::Reg::UpdateMask<bfloat16_t>(dataCount);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(inputReg0, inputReg1, input,
                                                                            inputElementCountPerLoop);
            AscendC::Reg::And(exponentReg0, (AscendC::Reg::RegTensor<uint16_t>&)inputReg0, exponentMaskReg, dataMask0);
            AscendC::Reg::And(exponentReg1, (AscendC::Reg::RegTensor<uint16_t>&)inputReg1, exponentMaskReg, dataMask0);
            AscendC::Reg::Max(maxExponentReg, exponentReg0, exponentReg1, dataMask0);
            AscendC::Reg::ReduceMaxWithDataBlock(maxExponentReg, maxExponentReg, dataMask0);
            AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExp, maxExponentReg, unalignReg, scaleElementCountPerLoop);
        }
        AscendC::Reg::DataCopyUnAlignPost(maxExp, unalignReg, 0);
    }
}

#ifdef DEEPEP_EP32_N256
// Two vectors contain 64 rows of [K0,K32,K64,K96] E8M0 bytes held in uint16 lanes.
// Unzip pairs before packing the low bytes. The reciprocal stream stays interleaved.
__simd_callee__ inline void StoreScalePlanes(__ubuf__ uint16_t* dst, AscendC::Reg::RegTensor<uint16_t>& scales,
                                             AscendC::Reg::RegTensor<uint16_t>& first, uint32_t index,
                                             uint32_t planeBytes, uint32_t pitch)
{
    using namespace AscendC::Reg;
    if (!(index & 1U)) {
        auto all = CreateMask<uint16_t, MaskPattern::ALL>();
        Adds(first, scales, static_cast<uint16_t>(0), all);
    }
    const uint32_t offset = (index >> 1U) * 64U;
    uint32_t remaining = planeBytes - offset * 2U;
    if ((index & 1U) || remaining <= 64U) {
        RegTensor<uint32_t> low, high;
        DeInterleave(low, high, reinterpret_cast<RegTensor<uint32_t>&>(first),
                     reinterpret_cast<RegTensor<uint32_t>&>(scales));
        auto valid = UpdateMask<uint16_t>(remaining);
        StoreAlign<uint16_t, StoreDist::DIST_PACK_B16>(dst + offset, reinterpret_cast<RegTensor<uint16_t>&>(low), valid);
        StoreAlign<uint16_t, StoreDist::DIST_PACK_B16>(dst + pitch + offset,
                                                       reinterpret_cast<RegTensor<uint16_t>&>(high), valid);
    }
}
#endif

template <typename OutputType, bool Panel = false>
__aicore__ inline void ComputeMxScale(__ubuf__ uint16_t* maxExp, __ubuf__ uint16_t* outputScale,
                                      __ubuf__ uint16_t* reciprocalScale, uint32_t scaleCount, uint16_t scaleLoopCount)
{
    const uint16_t outputMaxExponent = GetOutputMaxExponent<OutputType>();
#ifdef DEEPEP_EP32_N256
    const uint32_t planeBytes = scaleCount / 2U, pitch = scaleCount > 256U ? 128U : 64U;
#endif
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> exponentMaskReg, maxExponentReg;
        AscendC::Reg::Duplicate(exponentMaskReg, BF16_EXPONENT_MASK);
        AscendC::Reg::MaskReg validExponentMask, nonzeroMask, scaleMask;
        AscendC::Reg::RegTensor<uint16_t> outputMaxExponentReg, sharedExponentReg, outputScaleReg;
        AscendC::Reg::RegTensor<uint16_t> exponentBiasReg, reciprocalScaleReg;
        AscendC::Reg::Duplicate(outputMaxExponentReg, outputMaxExponent);
        AscendC::Reg::Duplicate(exponentBiasReg, BF16_EXPONENT_BIAS);
        AscendC::Reg::RegTensor<uint16_t> fp8NanReg, zeroReg, bf16NanReg;
        AscendC::Reg::Duplicate(fp8NanReg, FP8_NAN_EXPONENT);
        AscendC::Reg::Duplicate(zeroReg, 0);
        AscendC::Reg::Duplicate(bf16NanReg, BF16_NAN_VALUE);
        AscendC::Reg::MaskReg belowMaxExponentMask, specialExponentMask;
        AscendC::Reg::RegTensor<uint16_t> specialExponentReg;
        AscendC::Reg::Duplicate(specialExponentReg, SPECIAL_EXPONENT_THRESHOLD);
#ifdef DEEPEP_EP32_N256
        AscendC::Reg::RegTensor<uint16_t> first;
#endif
        for (uint16_t loopIndex = 0; loopIndex < scaleLoopCount; loopIndex++) {
            scaleMask = AscendC::Reg::UpdateMask<uint16_t>(scaleCount);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExponentReg, maxExp, SCALE_ELEMENT_COUNT_PER_VECTOR);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(validExponentMask, maxExponentReg, exponentMaskReg,
                                                                  scaleMask);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(nonzeroMask, maxExponentReg, zeroReg, scaleMask);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::LE>(belowMaxExponentMask, maxExponentReg,
                                                                  outputMaxExponentReg, scaleMask);
            AscendC::Reg::Select<uint16_t>(maxExponentReg, outputMaxExponentReg, maxExponentReg, belowMaxExponentMask);
            AscendC::Reg::Sub(sharedExponentReg, maxExponentReg, outputMaxExponentReg, scaleMask);
            AscendC::Reg::ShiftRights(outputScaleReg, sharedExponentReg, BF16_EXPONENT_SHIFT, scaleMask);
            AscendC::Reg::Select<uint16_t>(outputScaleReg, outputScaleReg, fp8NanReg, validExponentMask);
            AscendC::Reg::Select<uint16_t>(outputScaleReg, outputScaleReg, zeroReg, nonzeroMask);
#ifdef DEEPEP_EP32_N256
            if constexpr (Panel) {
                StoreScalePlanes(outputScale, outputScaleReg, first, loopIndex, planeBytes, pitch);
            } else
#endif
            {
                AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::StoreDist::DIST_PACK_B16>(outputScale, outputScaleReg,
                                                                               SCALE_PACK_ELEMENT_COUNT, scaleMask);
            }
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::EQ>(specialExponentMask, sharedExponentReg,
                                                                  exponentBiasReg, scaleMask);
            AscendC::Reg::Sub(reciprocalScaleReg, exponentBiasReg, sharedExponentReg, scaleMask);
            AscendC::Reg::Select<uint16_t>(reciprocalScaleReg, reciprocalScaleReg, bf16NanReg, validExponentMask);
            AscendC::Reg::Select<uint16_t>(reciprocalScaleReg, reciprocalScaleReg, zeroReg, nonzeroMask);
            AscendC::Reg::Select<uint16_t>(reciprocalScaleReg, specialExponentReg, reciprocalScaleReg,
                                           specialExponentMask);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                reciprocalScale, reciprocalScaleReg, SCALE_ELEMENT_COUNT_PER_VECTOR, scaleMask);
        }
    }
}

}  // namespace MxQuant
}  // namespace DEEPEP_MEGAMOE_IMPL_NAMESPACE

#endif  // defined(__DAV_C310__)
#endif  // MEGA_MOE_ARCH35_MX_QUANT_COMPUTE_SCALE_H
