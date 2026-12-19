// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_TOKEN_QUANT_H
#define MEGA_MOE_TOKEN_QUANT_H

#include "../common/mega_moe_mxfp8_utils.hpp"
#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"
#ifdef DEEPEP_MEGAMOE_ROCE
#include "kernels/mega_moe_ep32/stage/mega_moe_dispatch_packet_vf.hpp"
#endif

namespace MegaMoeImpl {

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
    uint32_t quantTokenScaleAlignBytes = quantTokenAlignBytes + quantScaleAlignBytes;
    if constexpr (TopkWeightsPrefetch) {
        uint32_t weightAlignBytes = Ops::Base::CeilAlign(static_cast<uint32_t>(params.tilingData->topK * sizeof(float)),
                                                         static_cast<uint32_t>(ALIGN_32));
        quantTokenScaleAlignBytes += weightAlignBytes;
    }
    return {quantTokenAlignBytes, quantScaleAlignBytes, quantTokenScaleAlignBytes, quantScaleNumAlignPerToken};
}

template <typename ActivationType>
struct QuantProcessScratch {
    LocalTensor<bfloat16_t> xInTensor0;
    LocalTensor<bfloat16_t> xInTensor1;
    LocalTensor<ActivationType> xOutTensor0;
    LocalTensor<ActivationType> xOutTensor1;
    LocalTensor<uint16_t> mxTempTensor;
#ifdef DEEPEP_EP32_NATIVE
    uint32_t laneBuffer = 0;
#endif
};

template <typename TopkWeightsType, typename ActivationType, bool TopkWeightsPrefetch>
__aicore__ inline void LoadTopkWeightsToUb(const Params& params, const QuantProcessConfig& config,
                                           QuantProcessScratch<ActivationType>& scratch,
                                           const LocalTensor<ActivationType>& xOutTensor, int32_t tokenIndex,
                                           TEventID event)
{
    if constexpr (TopkWeightsPrefetch) {
        GlobalTensor<TopkWeightsType> weightGm;
        weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ TopkWeightsType*>(
            params.probsGmAddr +
            static_cast<uint64_t>(tokenIndex) * params.tilingData->topK * sizeof(TopkWeightsType)));
        uint32_t weightOffsetInUb = config.quantTokenAlignBytes + config.quantScaleAlignBytes;
        if constexpr (Std::IsSame<TopkWeightsType, bfloat16_t>::value) {
            LocalTensor<TopkWeightsType> weightBf16Tmp =
                scratch.mxTempTensor.template ReinterpretCast<TopkWeightsType>();
            DataCopyPad(weightBf16Tmp, weightGm,
                        {1U, static_cast<uint32_t>(params.tilingData->topK * sizeof(TopkWeightsType)), 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            SetFlag<AscendC::HardEvent::MTE2_V>(event);
            WaitFlag<AscendC::HardEvent::MTE2_V>(event);
            LocalTensor<float> weightFp32Ub = xOutTensor[weightOffsetInUb].template ReinterpretCast<float>();
            Cast(weightFp32Ub, weightBf16Tmp, AscendC::RoundMode::CAST_NONE, params.tilingData->topK);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<TopkWeightsType> weightUb =
                xOutTensor[weightOffsetInUb].template ReinterpretCast<TopkWeightsType>();
            DataCopyPad(weightUb, weightGm,
                        {1U, static_cast<uint32_t>(params.tilingData->topK * sizeof(TopkWeightsType)), 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            SetFlag<AscendC::HardEvent::MTE2_V>(event);
            WaitFlag<AscendC::HardEvent::MTE2_V>(event);
        }
    }
}

// 原型：MegaMoe::QuantProcessInRank。量化一个逻辑 AIV 任务负责的本卡 token。
// FP8 输入只重排为原来的逐 token 通信记录；不解量化、不重复量化。
#ifdef DEEPEP_MEGAMOE_ROCE
__aicore__ inline void StoreDispatchPackets(LocalTensor<uint8_t> row, LocalTensor<bfloat16_t> input,
                                            const Params& params, uint32_t token, uint32_t bytes)
{
    if (!UseHierarchicalRoce(params.tilingData)) return;
    const uint32_t packets = DispatchPacketCount(bytes);
    auto packet = input.template ReinterpretCast<uint8_t>();
    PipeBarrier<PIPE_V>();
    asc_vf_call<PackDispatchVF>(reinterpret_cast<__ubuf__ uint32_t*>(row.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ uint32_t*>(packet.GetPhyAddr()), bytes / sizeof(uint32_t),
                                packets, params.tilingData->hierarchicalSequence);
    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID5>();
    GlobalTensor<uint8_t> destination;
    destination.SetGlobalBuffer(params.peermemInfo.dispatchPacketPtr);
    DataCopy(destination[token * packets * RAIL_PACKET_BYTES], packet, packets * RAIL_PACKET_BYTES);
}

template <typename ActivationType>
__aicore__ inline void PackFp8LocalTokens(const WorkRange& range, uint32_t hidden, const Params& params,
                                          const QuantProcessConfig& config,
                                          QuantProcessScratch<ActivationType>& scratch)
{
#else
template <typename ActivationType, bool TopkWeightsPrefetch = false>
__aicore__ inline void PackFp8LocalTokens(const WorkRange& range, uint32_t hidden, const Params& params,
                                          const QuantProcessConfig& config,
                                          QuantProcessScratch<ActivationType>& scratch)
{
#endif
    GlobalTensor<uint8_t> input, scales, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.aGmAddr));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.inputScaleGmAddr));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(params.peermemInfo.quantTokenScalePtr));
    const uint32_t scaleBytes = config.quantScaleNumAlignPerToken;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    for (uint32_t index = 0; index < range.count; ++index) {
        const uint64_t row = range.start + index;
        const auto event = index % DOUBLE_BUFFER == 0 ? EVENT_ID0 : EVENT_ID1;
        auto buffer = (index % DOUBLE_BUFFER == 0 ? scratch.xOutTensor0 : scratch.xOutTensor1)
                          .template ReinterpretCast<uint8_t>();
        WaitFlag<HardEvent::MTE3_MTE2>(event);
        DataCopyPad(buffer, input[row * hidden], {1U, hidden, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        DataCopyPad(buffer[config.quantTokenAlignBytes], scales[row * scaleBytes], {1U, scaleBytes, 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
#ifndef DEEPEP_MEGAMOE_ROCE
        if constexpr (TopkWeightsPrefetch) {
            // FP8 direct input bypasses QuantizeLocalTokens' BF16 branch, but
            // must still append the same FP32 top-k payload before Dispatch.
            GlobalTensor<float> weights;
            weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.probsGmAddr));
            auto weightUb = buffer[config.quantTokenAlignBytes + config.quantScaleAlignBytes]
                                .template ReinterpretCast<float>();
            DataCopyPad(weightUb, weights[row * params.tilingData->topK],
                        {1U, static_cast<uint32_t>(params.tilingData->topK * sizeof(float)), 0U, 0U, 0U},
                        {false, 0U, 0U, 0.0F});
        }
#endif
        SetFlag<HardEvent::MTE2_MTE3>(event);
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        DataCopyPad(output[row * config.quantTokenScaleAlignBytes], buffer,
                    {1U, config.quantTokenScaleAlignBytes, 0U, 0U, 0U});
#ifdef DEEPEP_MEGAMOE_ROCE
        if (UseHierarchicalRoce(params.tilingData)) {
            SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID5>();
            StoreDispatchPackets(buffer, index % DOUBLE_BUFFER == 0 ? scratch.xInTensor0 : scratch.xInTensor1, params,
                                 row, config.quantTokenScaleAlignBytes);
        }
#endif
        SetFlag<HardEvent::MTE3_MTE2>(event);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

#ifdef DEEPEP_EP32_NATIVE
#ifdef DEEPEP_EP32_DIRECT96
__aicore__ inline void PackSenderLane(const Params& params, uint32_t lane, uint32_t address,
                                      const LocalTensor<int32_t>& ids, uint32_t rank)
#else
__aicore__ inline void PackSenderLane(const Params& params, uint32_t lane, uint32_t address)
#endif
{
    if (lane >= HIERARCHICAL_DISPATCH_QPS || lane >= params.tilingData->bs) return;
    LocalTensor<uint8_t> rows(TPosition::VECCALC, address, NATIVE_LANE_BYTES);
    GlobalTensor<uint8_t> x, scale, packets;
    x.SetGlobalBuffer(params.aGmAddr);
    scale.SetGlobalBuffer(params.inputScaleGmAddr);
    packets.SetGlobalBuffer(params.peermemInfo.dispatchPacketPtr);
    // Strides are gaps in 32 B blocks. Reuse the lane scratch only after each batch retires.
    constexpr uint16_t row = NATIVE_ROW / 32U, data = NATIVE_H / 32U, sf = (NATIVE_SF + 31U) / 32U;
    for (uint32_t first = lane; first < params.tilingData->bs; first += 16U * NATIVE_LANE_ROWS) {
        const uint32_t left = (params.tilingData->bs - first + 15U) / 16U;
        const uint16_t count = left < NATIVE_LANE_ROWS ? left : NATIVE_LANE_ROWS;
        DataCopy(rows, x[first * NATIVE_H], DataCopyParams{count, data, 15U * data, row - data});
        if constexpr (!(NATIVE_SF % 32U)) {
            DataCopy(rows[NATIVE_X], scale[first * NATIVE_SF], DataCopyParams{count, sf, 15U * sf, row - sf});
        } else {
            DataCopyPad(rows[NATIVE_X], scale[first * NATIVE_SF],
                        {count, NATIVE_SF, 15U * NATIVE_SF, row - sf, 0U}, {true, 0U, 0U, 0U});
        }
        // Tail padding is transmitted to a peer. Initialize it on every reuse.
        auto words = rows.ReinterpretCast<int32_t>();
        for (uint32_t i = 0; i < count; ++i) {
            if constexpr (NATIVE_X != NATIVE_H)
                Duplicate<int32_t>(words[(i * NATIVE_ROW + NATIVE_H) / 4U], 0, (NATIVE_X - NATIVE_H) / 4U);
            Duplicate<int32_t>(words[(i * NATIVE_ROW + NATIVE_DATA) / 4U], 0, (NATIVE_ROW - NATIVE_DATA) / 4U);
        }
        SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID5>();
        SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
        const uint32_t seq = params.tilingData->hierarchicalSequence;
#ifdef DEEPEP_EP32_DIRECT96
        for (uint32_t i = 0; i < 6U; ++i) {
            const uint32_t targets = ids.GetValue(64U + i);
            const uint32_t remote = (targets >> ((1U - rank / 16U) * 16U)) & 65535U;
            const uint32_t end = (i + 1U) * NATIVE_ROW / 4U - (i == 5U ? 8U : 0U);
            words.SetValue(end - 2U, remote);
            words.SetValue(end - 1U, seq);
            if (i == 5U && !remote && ids.GetValue(72U + i)) words.SetValue(end + 7U, seq);
        }
#else
        for (uint32_t i = 0; i < count; ++i) words.SetValue((i + 1U) * NATIVE_ROW / 4U - 1U, seq);
#endif
        SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID5>();
        DataCopy(packets[first * NATIVE_ROW], rows, DataCopyParams{count, row, 0U, 15U * row});
        SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID5>();
#ifndef DEEPEP_EP32_DIRECT96
        SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID5>();
        SyncFuncStatic<HardEvent::MTE3_V, SYNC_EVENT_ID5>();
#endif
    }
}
#endif

template <int32_t QuantMode, typename QuantOutType, typename ActivationType, typename TopkWeightsType,
          bool TopkWeightsPrefetch>
__aicore__ inline void QuantizeLocalTokens(const AivJobContext& job, const MoeStageCommonConfig& common,
                                           const Params& params, const QuantProcessConfig& config,
                                           QuantProcessScratch<ActivationType>& scratch)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
#if defined(DEEPEP_EP32_NATIVE) && !defined(DEEPEP_EP32_DIRECT96)
    if (scratch.laneBuffer) {
        PackSenderLane(params, HierarchicalDispatchLane(job.jobIndex), scratch.laneBuffer);
        return;
    }
#endif
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, job.jobIndex, job.totalJobs, 1U);
    if (tokenRange.count == 0U) {
        return;
    }
    uint32_t hiddenDim = common.tokenHiddenDim;
    if (params.inputScaleGmAddr != nullptr) {
#ifdef DEEPEP_MEGAMOE_ROCE
        PackFp8LocalTokens(tokenRange, hiddenDim, params, config, scratch);
#else
        PackFp8LocalTokens<ActivationType, TopkWeightsPrefetch>(tokenRange, hiddenDim, params, config, scratch);
#endif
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
        if constexpr (!TopkWeightsPrefetch) {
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
            Mxfp8::ComputeFp8Token<bfloat16_t, QuantOutType>(srcAddr, maxExpAddr, mxScaleAddr, halfScaleAddr,
                                                             outDataAddr, hiddenDim, config.quantScaleNumAlignPerToken);
        }
        SetFlag<AscendC::HardEvent::V_MTE3>(event);
        WaitFlag<AscendC::HardEvent::V_MTE3>(event);
        auto xOutBytesTensor = xOutTensor.template ReinterpretCast<uint8_t>();
        DataCopyPad(dstGlobalTensor[static_cast<uint64_t>(index) * config.quantTokenScaleAlignBytes], xOutBytesTensor,
                    xCopyOutParams);
#ifdef DEEPEP_MEGAMOE_ROCE
        if (params.tilingData->bf16Decode && common.sharedExpertNum) {
            const uint32_t row = tokenRange.start + index;
            GlobalTensor<uint8_t> sharedData, sharedScales;
            sharedData.SetGlobalBuffer(params.workspaceInfo.sharedExpertInputDataPtr);
            sharedScales.SetGlobalBuffer(params.workspaceInfo.sharedExpertInputScalePtr);
            const uint32_t scaleBytes = config.quantScaleNumAlignPerToken;
            DataCopyPad(sharedData[row * hiddenDim], xOutBytesTensor, {1U, hiddenDim, 0U, 0U, 0U});
            DataCopyPad(sharedScales[row * scaleBytes], xOutBytesTensor[config.quantTokenAlignBytes],
                        {1U, scaleBytes, 0U, 0U, 0U});
        }
        StoreDispatchPackets(xOutBytesTensor, xInTensor, params, tokenRange.start + index,
                             config.quantTokenScaleAlignBytes);
#endif
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
    }
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_TOKEN_QUANT_H
