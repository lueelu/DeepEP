// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_TOKEN_QUANT_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_TOKEN_QUANT_H

#include "../../common/mega_moe_mxfp8_utils.hpp"
#include "../../mc2_common/quantize_functions.hpp"
#include "../common/mega_moe_utils.hpp"

namespace MegaMoeOptimizedImpl {

using namespace AscendC;

struct QuantProcessConfig {
    uint32_t quantTokenAlignBytes;
    uint32_t quantScaleAlignBytes;
    uint32_t quantTokenScaleAlignBytes;
    uint32_t quantScaleNumAlignPerToken;
};

/*
 * 计算量化通信记录的对齐布局（普通与 wave 编排模板共用）。
 * 记录布局 = Align256(token 数据) + Align32(scale) + prefetch 时附加 Align32(topk 权重)，
 * 与 host CalcDispatchBufferConfig 的 copyBufferBytes 契约恒相等。
 */
template <typename ActivationType, typename QuantScaleOutType, bool TopkWeightsPrefetch, uint32_t AElemsPerByte>
__aicore__ inline QuantProcessConfig CreateQuantProcessConfig(uint32_t tokenHiddenDim, const Params& params)
{
    uint32_t quantScaleNumAlignPerToken = Ops::Base::CeilDiv(tokenHiddenDim, static_cast<uint32_t>(ALIGN_32));
    uint32_t quantTokenAlignBytes =
        Ops::Base::CeilAlign(tokenHiddenDim / AElemsPerByte, static_cast<uint32_t>(ALIGN_256)) * sizeof(ActivationType);
    uint32_t quantScaleAlignBytes = Ops::Base::CeilAlign(
        quantScaleNumAlignPerToken * static_cast<uint32_t>(sizeof(QuantScaleOutType)), static_cast<uint32_t>(ALIGN_32));
    // Packed FP4 leaves room for all routing scores within the FP8 allocation.
    uint32_t weightBytes = ALIGN_32;
    if constexpr (AElemsPerByte == 2U) {
        weightBytes = Ops::Base::CeilAlign(static_cast<uint32_t>(params.tilingData->topK * sizeof(float)),
                                          static_cast<uint32_t>(ALIGN_32));
    }
    uint32_t quantTokenScaleAlignBytes = quantTokenAlignBytes + quantScaleAlignBytes + weightBytes;

    return {quantTokenAlignBytes, quantScaleAlignBytes, quantTokenScaleAlignBytes, quantScaleNumAlignPerToken};
}

template <typename ActivationType>
struct QuantProcessScratch {
    LocalTensor<bfloat16_t> xInTensor0;
    LocalTensor<bfloat16_t> xInTensor1;
    LocalTensor<ActivationType> xOutTensor0;
    LocalTensor<ActivationType> xOutTensor1;
    LocalTensor<uint16_t> mxTempTensor;
    // 仅FP8打包时复用整个量化scratch；两槽容量由真实连续span推导。
    LocalTensor<uint8_t> fp8PackTensor;
    uint32_t fp8PackRowsPerSlot = 1U;
};

template <typename TopkWeightsType, typename ActivationType, bool TopkWeightsPrefetch>
__aicore__ inline void LoadTopkWeightsToUb(const Params& params, const QuantProcessConfig& config,
                                           QuantProcessScratch<ActivationType>& scratch,
                                           const LocalTensor<ActivationType>& xOutTensor, int32_t tokenIndex,
                                           TEventID event)
{
    if (params.tilingData->topkWeightsPrefetch == 0U) return;
    GlobalTensor<float> weights;
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.probsGmAddr));
    auto dst = xOutTensor[config.quantTokenAlignBytes + config.quantScaleAlignBytes].template ReinterpretCast<float>();
    DataCopyPad(dst, weights[static_cast<uint64_t>(tokenIndex) * params.tilingData->topK],
                {1U, params.tilingData->topK * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
}

// 原型：MegaMoe::QuantProcessInRank。量化一个逻辑 AIV 任务负责的本卡 token。
// 已量化输入只重排为原来的逐 token 通信记录；不解量化、不重复量化。
template <typename ActivationType>
__aicore__ inline void PackQuantizedLocalTokens(const WorkRange& range, uint32_t hidden, const Params& params,
                                          const QuantProcessConfig& config,
                                          QuantProcessScratch<ActivationType>& scratch)
{
    GlobalTensor<uint8_t> input, scales, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.aGmAddr));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.inputScaleGmAddr));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.peermemInfo.quantTokenScalePtr));
    const uint32_t scaleBytes = config.quantScaleNumAlignPerToken;
    const uint32_t rowsPerSlot = scratch.fp8PackRowsPerSlot;
    const uint32_t slotBytes = rowsPerSlot * config.quantTokenScaleAlignBytes;
    // GM->UB DataCopyPad的dstStride以32B为单位，blockLen以byte为单位。
    // 自动对齐仅占用每行内部padding；记录stride和scale起点均32B对齐。
    const uint32_t inputGap =
        (config.quantTokenScaleAlignBytes - Ops::Base::CeilAlign(hidden, static_cast<uint32_t>(ALIGN_32))) / ALIGN_32;
    const uint32_t scaleGap =
        (config.quantTokenScaleAlignBytes - Ops::Base::CeilAlign(scaleBytes, static_cast<uint32_t>(ALIGN_32))) /
        ALIGN_32;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t sequence = 0U;
    for (uint32_t index = 0; index < range.count; index += rowsPerSlot) {
        const uint64_t row = range.start + index;
        const uint32_t remaining = static_cast<uint32_t>(range.count - index);
        const uint32_t count = rowsPerSlot < remaining ? rowsPerSlot : remaining;
        const uint32_t slot = sequence++ % DOUBLE_BUFFER;
        const auto event = slot == 0U ? EVENT_ID0 : EVENT_ID1;
        // 未声明可复用span的其他后端保持原单行槽，不访问未初始化的fp8PackTensor。
        auto buffer =
            rowsPerSlot > 1U
                ? scratch.fp8PackTensor[slot * slotBytes]
                : (slot == 0U ? scratch.xOutTensor0 : scratch.xOutTensor1).template ReinterpretCast<uint8_t>();
        WaitFlag<HardEvent::MTE3_MTE2>(event);
        DataCopyPad(buffer, input[row * hidden], {static_cast<uint16_t>(count), hidden, 0U, inputGap, 0U},
                    {false, 0U, 0U, 0U});
        DataCopyPad(buffer[config.quantTokenAlignBytes], scales[row * scaleBytes],
                    {static_cast<uint16_t>(count), scaleBytes, 0U, scaleGap, 0U}, {false, 0U, 0U, 0U});
        if (params.tilingData->topkWeightsPrefetch != 0U) {
            GlobalTensor<uint8_t> weights;
            weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.probsGmAddr));
            DataCopyPad(buffer[config.quantTokenAlignBytes + config.quantScaleAlignBytes],
                        weights[row * params.tilingData->topK * sizeof(float)],
                        {static_cast<uint16_t>(count), params.tilingData->topK * static_cast<uint32_t>(sizeof(float)),
                         0U, (config.quantTokenAlignBytes + config.quantScaleAlignBytes) / ALIGN_32, 0U},
                        {false, 0U, 0U, 0U});
        }
        SetFlag<HardEvent::MTE2_MTE3>(event);
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        DataCopyPad(output[row * config.quantTokenScaleAlignBytes], buffer,
                    {1U, count * config.quantTokenScaleAlignBytes, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_MTE2>(event);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <int32_t QuantMode, typename QuantOutType, typename ActivationType, typename TopkWeightsType,
          bool TopkWeightsPrefetch>
__aicore__ inline void QuantizeLocalTokens(const AivJobContext& job, const MoeStageCommonConfig& common,
                                           const Params& params, const QuantProcessConfig& config,
                                           QuantProcessScratch<ActivationType>& scratch)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, job.jobIndex, job.totalJobs, 1U);
    if (tokenRange.count == 0U) {
        return;
    }
    uint32_t hiddenDim = common.tokenHiddenDim;
    if (params.inputScaleGmAddr != nullptr) {
        constexpr uint32_t density = PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE;
        PackQuantizedLocalTokens(tokenRange, hiddenDim / density, params, config, scratch);
        return;
    }
    GlobalTensor<bfloat16_t> srcGlobalTensor;
    GlobalTensor<uint8_t> dstGlobalTensor;
    srcGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.aGmAddr) +
                                    static_cast<uint64_t>(tokenRange.start) * hiddenDim);
    dstGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.peermemInfo.quantTokenScalePtr) +
                                    static_cast<uint64_t>(tokenRange.start) * config.quantTokenScaleAlignBytes);
    DataCopyParams xCopyInParams = {1U, static_cast<uint16_t>(hiddenDim * sizeof(bfloat16_t)), 0U, 0U};
    DataCopyPadParams xCopyInPadParams{true, 0, 0, 0};
    DataCopyExtParams xCopyOutParams = {1U, config.quantTokenScaleAlignBytes, 0U, 0U, 0U};
    __ubuf__ uint16_t* maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(scratch.mxTempTensor.GetPhyAddr());
    __ubuf__ uint16_t* halfScaleAddr = reinterpret_cast<__ubuf__ uint16_t*>(
        scratch.mxTempTensor[Ops::Base::CeilAlign(config.quantScaleNumAlignPerToken, static_cast<uint32_t>(ALIGN_32))]
            .GetPhyAddr());
    // 量化 scratch（mxTemp/xOut0/xOut1/xIn0/xIn1）的跨 launch 残留清零由各编排的
    // SendAndQuantBuffInit 在分配处一次性完成（span 清零，与布局同源），见其注释。
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (uint32_t index = 0; index < tokenRange.count; ++index) {
        bool useFirstBuffer = index % DOUBLE_BUFFER == 0;
        auto event = useFirstBuffer ? EVENT_ID0 : EVENT_ID1;
        auto xInTensor = useFirstBuffer ? scratch.xInTensor0 : scratch.xInTensor1;
        auto xOutTensor = useFirstBuffer ? scratch.xOutTensor0 : scratch.xOutTensor1;
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
        DataCopyPad(xInTensor, srcGlobalTensor[static_cast<uint64_t>(index) * hiddenDim], xCopyInParams,
                    xCopyInPadParams);
        LoadTopkWeightsToUb<TopkWeightsType, ActivationType, TopkWeightsPrefetch>(params, config, scratch, xOutTensor,
                                                                                  tokenRange.start + index, event);
        {
            SetFlag<AscendC::HardEvent::MTE2_V>(event);
            WaitFlag<AscendC::HardEvent::MTE2_V>(event);
        }
        __ubuf__ bfloat16_t* srcAddr = (__ubuf__ bfloat16_t*)xInTensor.GetPhyAddr();
        __ubuf__ int8_t* outDataAddr = (__ubuf__ int8_t*)xOutTensor.GetPhyAddr();
        __ubuf__ uint16_t* mxScaleAddr = (__ubuf__ uint16_t*)xOutTensor[config.quantTokenAlignBytes].GetPhyAddr();

        if constexpr (QuantMode == E2M1_QUANT) {
            Quant::ComputeMaxExp(srcAddr, maxExpAddr, hiddenDim);
            Quant::ComputeScale<QuantOutType>(maxExpAddr, mxScaleAddr, halfScaleAddr,
                                              config.quantScaleNumAlignPerToken);
            Quant::ComputeFp4Data<bfloat16_t, QuantOutType, AscendC::RoundMode::CAST_TRUNC,
                                  AscendC::RoundMode::CAST_RINT>(srcAddr, halfScaleAddr, outDataAddr, hiddenDim);
        } else {
            MegaMoeImpl::Mxfp8::ComputeFp8Token<bfloat16_t, QuantOutType>(srcAddr, maxExpAddr, mxScaleAddr,
                                                                          halfScaleAddr, outDataAddr, hiddenDim,
                                                                          config.quantScaleNumAlignPerToken);
        }
        SetFlag<AscendC::HardEvent::V_MTE3>(event);
        WaitFlag<AscendC::HardEvent::V_MTE3>(event);
        auto xOutBytesTensor = xOutTensor.template ReinterpretCast<uint8_t>();
        DataCopyPad(dstGlobalTensor[static_cast<uint64_t>(index) * config.quantTokenScaleAlignBytes], xOutBytesTensor,
                    xCopyOutParams);
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
    }
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

}  // namespace MegaMoeOptimizedImpl

#endif  // DEEPEP_OPTIMIZED_MEGA_MOE_TOKEN_QUANT_H
