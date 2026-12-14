/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_CATLASS_BLOCK_PROLOGUE_A8W4_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_CATLASS_BLOCK_PROLOGUE_A8W4_HPP

#include "../../catlass_gmm/resource.hpp"
#include "a8w4_k_plan.hpp"
#include "packed_weight_tiles.hpp"
#include "../../catlass_gmm/weight_copy_plan.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/numeric_size.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Block {
template <class ArchTag, uint32_t L1B_STAGES_, class InType_, class OutType_, class TileShapeL1_, class TileCopy_>
struct MegaMoeOptimizedBlockPrologueA8W4 {
public:
    using DispatchPolicy = MxA8W4Prologue<ArchTag, L1B_STAGES_>;
    using Buffers = MegaMoeOptimizedImpl::GmmKernel::A8W4BufferPlan;
    using ElementIn = typename InType_::Element;
    using ElementOut = typename OutType_::Element;
    using LayoutIn = typename InType_::Layout;
    using LayoutOut = typename OutType_::Layout;
    static constexpr bool PACKED_WEIGHT = std::is_same_v<LayoutIn, layout::Weight4BitnZ>;
    using TileShapeL1 = TileShapeL1_;
    using TileCopy = TileCopy_;
    using LayoutPrologueB = typename TileCopy::LayoutPrologueB;

    static constexpr uint32_t L1B_STAGES = DispatchPolicy::L1B_STAGES;

    struct Params {
        TileShapeL1 tileShapeL1;
        LayoutPrologueB layoutPrologueB;
        bool hasBias;
        MegaMoeResource& resource;
    };

    struct VfParamsNz {
        uint32_t loopKNum;
        uint32_t innerLoopNum;
        uint32_t loopKDstStride;
        uint32_t innerDstStride;
        uint32_t nRealSizeAlign;
        __ubuf__ ElementIn* weightInUbAddr;
        __ubuf__ ElementOut* weightOutUbAddr;
    };

    static_assert(PACKED_WEIGHT || (std::is_same_v<LayoutIn, layout::nZ> && std::is_same_v<ElementIn, __fp8e4m3>),
                  "MegaMoE weights require packed FP4 NZ or FP8 NZ");
    static_assert(tla::get<1>(TileShapeL1{}) * tla::get<2>(TileShapeL1{}) <= 64 * 1024,
                  "Single-AIV weight output exceeds its UB stage");
    static_assert(L1B_STAGES == Buffers::BStages, "AIC/AIV0 must share the B stage count");

    CATLASS_DEVICE
    MegaMoeOptimizedBlockPrologueA8W4(const Params& params, bool activate = true)
    {
        // Persistent GMM1 contexts also exist on AIV1, which owns no prologue resources.
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            // Assign L1/L0A/L0B space for each stages
            l1BTensorList[i] =
                params.resource.l1Buf.template GetBufferByByte<ElementOut>(Buffers::BBase + i * Buffers::BBytes);
        }
        if constexpr (!PACKED_WEIGHT) {
            // 共享 FP8 只搬运不解包；两个64KiB槽由 MTE3->MTE2 保护，未占用 AIV1 UB。
            for (uint32_t i = 0; i < UB_OUTPUT_STAGES; ++i) {
                ubCastOutTensor[i] = params.resource.ubBuf.template GetBufferByByte<ElementOut>(i * UB_OUTPUT_BYTES);
                ubOutputEventList[i] = i;
            }
        } else {
            // 三个 packed 输入槽 [0,96KiB)，两个 FP8 输出槽 [96,224KiB)。
            // 输入只等 V 读完，输出只等 MTE3 读完，两套游标/credit 不再绑定。
            for (uint32_t i = 0; i < UB_INPUT_STAGES; i++) {
                ubCastInTensor[i] = params.resource.ubBuf.template GetBufferByByte<ElementIn>(i * UB_INPUT_BYTES);
                ubInputEventList[i] = i;
            }
            for (uint32_t i = 0; i < UB_OUTPUT_STAGES; i++) {
                ubCastOutTensor[i] = params.resource.ubBuf.template GetBufferByByte<ElementOut>(
                    UB_INPUT_STAGES * UB_INPUT_BYTES + i * 256U);
                ubOutputEventList[i] = i;
            }
        }
        if (activate) {
            Activate();
        }
    }

    CATLASS_DEVICE
    void Activate()
    {
        if (active_ || AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        l1BListId = ubInputListId = ubOutputListId = 0;
        if constexpr (!PACKED_WEIGHT) {
            for (uint32_t i = 0; i < UB_OUTPUT_STAGES; ++i) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ubOutputEventList[i]);
            }
        } else {
            for (uint32_t i = 0; i < UB_INPUT_STAGES; ++i) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[i]);
            }
            for (uint32_t i = 0; i < UB_OUTPUT_STAGES; ++i) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[i]);
            }
        }
        active_ = true;
    }

    CATLASS_DEVICE
    void MovePipelineTo(MegaMoeOptimizedBlockPrologueA8W4& next)
    {
        // 输入三槽与输出两槽独立轮转；交接必须同时保留两个游标和未消费的 credit。
        next.l1BListId = l1BListId;
        next.ubInputListId = ubInputListId;
        next.ubOutputListId = ubOutputListId;
        next.active_ = active_;
        active_ = false;
    }

    CATLASS_DEVICE
    void Deactivate()
    {
        if (!active_) {
            return;
        }
        if constexpr (!PACKED_WEIGHT) {
            for (uint32_t i = 0; i < UB_OUTPUT_STAGES; ++i) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ubOutputEventList[i]);
            }
        } else {
            for (uint32_t i = 0; i < UB_INPUT_STAGES; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[i]);
            }
            for (uint32_t i = 0; i < UB_OUTPUT_STAGES; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[i]);
            }
        }
        active_ = false;
    }

    CATLASS_DEVICE
    ~MegaMoeOptimizedBlockPrologueA8W4()
    {
        Deactivate();
    }

    template <class TensorBIn, class ActualBlockShape>
    CATLASS_DEVICE void operator()(const TensorBIn& bGlobal, const ActualBlockShape& actualBlockShape,
                                   const Params& params, bool allowDynamicB = false, uint32_t weightN = 0U)
    {
        uint32_t kSize = tla::get<0>(params.layoutPrologueB.originShape());
        const auto kPlan = MegaMoeOptimizedImpl::GmmKernel::MakeA8W4KPlan(actualBlockShape.m());
        const uint32_t kL1Size = kPlan.kb;
        const uint32_t kGmLoop = CeilDiv(kSize, kL1Size);

        // AIV1 runs dispatch/epilogue concurrently and must never enter this pipeline.
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (uint32_t kLoopIdx = 0; kLoopIdx < kGmLoop; ++kLoopIdx) {
            uint32_t actualK = Min(kL1Size, kSize - kLoopIdx * kL1Size);
            for (uint32_t n = 0; n < actualBlockShape.n(); n += kPlan.bColumns) {
                const uint32_t columns = Min(kPlan.bColumns, actualBlockShape.n() - n);
                auto layout = tla::MakeLayout<ElementOut, LayoutOut>(kL1Size, columns);
                auto tensorL1B = tla::MakeTensor(l1BTensorList[l1BListId], layout, Arch::PositionL1{});
                auto gmTile = GetTile(bGlobal, tla::MakeCoord(kLoopIdx * kL1Size, n), tla::MakeShape(actualK, columns));
                auto l1Tile = GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(actualK, columns));
                if constexpr (PACKED_WEIGHT) {
                    ProcessL1Nz(l1Tile, gmTile, kSize, kLoopIdx * kL1Size, weightN + n);
                } else {
                    CopyFp8NzToL1(l1Tile, gmTile, tla::get<1>(params.layoutPrologueB.originShape()), weightN + n,
                                  kLoopIdx * kL1Size, actualK, columns);
                }
                ubInputListId = (ubInputListId + 1U) % UB_INPUT_STAGES;
                ubOutputListId = (ubOutputListId + 1U) % UB_OUTPUT_STAGES;
                // 小M每K窗口依次发布N0/N128；每个独立64KiB槽均有自己的full/empty。
                AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + l1BListId);
                l1BListId = (l1BListId + 1) % L1B_STAGES;
            }
        }
    }

    template <class TensorOut, class TensorIn>
    __aicore__ inline void CopyFp8NzToL1(const TensorOut& out, const TensorIn& in, uint32_t fullN, uint32_t startN,
                                         uint32_t startK, uint32_t tileK, uint32_t tileN)
    {
        const uint16_t event = ubOutputEventList[ubOutputListId];
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
        const auto plan = MegaMoeImpl::GmmKernel::MakeFp8NzCopyPlan(fullN, startN, startK, tileK, tileN);
        AscendC::DataCopyExtParams copy{};
        copy.blockCount = plan.blocks;
        copy.blockLen = plan.blockBytes;
        copy.srcStride = plan.sourceGapBytes;
        copy.dstStride = 0;
        AscendC::DataCopyPadExtParams<ElementOut> padding{};
        AscendC::DataCopyPad(ubCastOutTensor[ubOutputListId], in.data()[plan.sourceOffset], copy, padding);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event);
        // L1仍由配对AIC的最后一次MTE1读取归还，不能用本核DMA完成替代。
        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + l1BListId);
        const auto dstOffset = out.layout()(out.coord());
        AscendC::DataCopy(out.data()[dstOffset], ubCastOutTensor[ubOutputListId], tileK * tileN);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
    }

    template <class TensorOut, class TensorIn>
    __aicore__ inline void ProcessL1Nz(const TensorOut& tensorOut, const TensorIn& tensorIn, uint32_t fullK,
                                       uint32_t startK, uint32_t startN)
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[ubInputListId]);
        uint32_t shapeN;
        uint32_t shapeK;

        shapeN = tla::get<1, 0>(tensorIn.shape()) * tla::get<1, 1>(tensorIn.shape());  // nZ
        shapeK = tla::get<0, 0>(tensorIn.shape()) * tla::get<0, 1>(tensorIn.shape());

        auto layoutCastIn = tla::MakeLayout<ElementOut, layout::Weight4BitnZ>(shapeK, shapeN);
        auto layoutCastOut = tla::MakeLayout<ElementOut, layout::nZ>(shapeK, shapeN);

        auto tensorCastIn = tla::MakeTensor(ubCastInTensor[ubInputListId], layoutCastIn, Catlass::Arch::PositionUB{});
        auto tensorCastOut =
            tla::MakeTensor(ubCastOutTensor[ubOutputListId], layoutCastOut, Catlass::Arch::PositionUB{});

        CopyNzInWeightTensor(tensorCastIn, tensorIn, fullK, startK, startN, shapeK, shapeN);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ubInputEventList[ubInputListId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ubInputEventList[ubInputListId]);

        AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + l1BListId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[ubOutputListId]);

        AntiQuantComputeNz(tensorCastOut, tensorCastIn);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubOutputEventList[ubOutputListId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubOutputEventList[ubOutputListId]);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[ubInputListId]);

        CopyUb2L1(tensorOut, tensorCastOut);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[ubOutputListId]);
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyNzInWeightTensor(TensorDst const& dstTensor, TensorSrc const& srcTensor, uint32_t fullK,
                                                uint32_t startK, uint32_t startN, uint32_t tileK, uint32_t tileN)
    {
        AscendC::DataCopyExtParams repeatParams;
        repeatParams.blockCount = tileN / 128U;
        repeatParams.blockLen = tileK * 64U;
        repeatParams.srcStride = (MegaMoeOptimizedImpl::GmmKernel::PackedWeightWindowK(fullK, startK) - tileK) * 64U;
        repeatParams.dstStride = 0;
        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        const uint64_t srcOffset = MegaMoeOptimizedImpl::GmmKernel::PackedWeightLogicalOffset(fullK, startN, startK);
        AscendC::DataCopyPadExtParams<typename TensorDst::Element> padParams;
        AscendC::DataCopyPad(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], repeatParams, padParams);
    }

    template <class TensorCastOut, class TensorCastIn>
    __aicore__ inline void AntiQuantComputeNz(const TensorCastOut& tensorCastOut, const TensorCastIn& tensorCastIn)
    {
        VfParamsNz params;
        params.weightInUbAddr = (__ubuf__ ElementIn*)tensorCastIn.data().GetPhyAddr();
        params.weightOutUbAddr = (__ubuf__ ElementOut*)tensorCastOut.data().GetPhyAddr();

        params.loopKNum = tla::get<0, 1>(tensorCastIn.shape());
        params.nRealSizeAlign = tla::get<1, 1>(tensorCastIn.shape()) * AscendC::BLOCK_CUBE;
        params.innerDstStride = AscendC::GetVecLen() * UB_OUTPUT_STAGES;
        params.innerLoopNum = (params.nRealSizeAlign * tla::get<0, 0>(tensorCastIn.shape())) /
                              static_cast<uint64_t>(AscendC::GetVecLen());
        params.loopKDstStride = params.innerLoopNum * params.innerDstStride;

        RegComputeNz<TensorCastOut, TensorCastIn>(params);
    }

    template <class TensorCastOut, class TensorCastIn>
    CATLASS_DEVICE_SIMD_VF void RegComputeNz(VfParamsNz params)
    {
        AscendC::Reg::RegTensor<int8_t> wShrReg;
        AscendC::Reg::RegTensor<int8_t> wShlReg;
        AscendC::Reg::RegTensor<int8_t> wAndReg;
        AscendC::Reg::RegTensor<int8_t> wLoad;
        AscendC::Reg::RegTensor<int8_t> wShl;
        AscendC::Reg::RegTensor<int8_t> wShr1;
        AscendC::Reg::RegTensor<int8_t> wAnd;

        AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg pregVsel = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();

        AscendC::Reg::Duplicate<int8_t, AscendC::Reg::MaskMergeMode::ZEROING>(wShrReg, E2M1_SHIFT_RIGHT_SIZE, preg);
        // uint16(4) 在相邻两个 byte lane 中产生 [4,0]，对应低/高 nibble。
        // 参考 DeepSeek 的交替移位方式，避免分别右移后再 Select；NZ 地址和缩放不变。
        AscendC::Reg::Duplicate<uint16_t, AscendC::Reg::MaskMergeMode::ZEROING>(
            (AscendC::Reg::RegTensor<uint16_t>&)wShlReg, static_cast<uint16_t>(SHIFT_LEFT_SIZE), pregVsel);
        AscendC::Reg::Duplicate<int8_t, AscendC::Reg::MaskMergeMode::ZEROING>(wAndReg, E2M1_AND_MASK, preg);

        for (uint16_t loopKIdx = 0; loopKIdx < params.loopKNum; ++loopKIdx) {
            for (uint16_t panelIdx = 0; panelIdx < params.nRealSizeAlign / 128U; ++panelIdx) {
                for (uint16_t vectorIdx = 0; vectorIdx < 16U; ++vectorIdx) {
                    // DIST_US_B8 load mode expands each packed B4 byte into lane-aligned B8 slots.
                    // Packed B4 address offset (bytes) = logical element index >> 1.
                    AscendC::Reg::AddrReg aregWeightB8In = AscendC::Reg::CreateAddrReg<uint8_t>(
                        loopKIdx, 2048U, panelIdx, params.loopKNum * 2048U, vectorIdx, 128U);
                    AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::LoadDist::DIST_US_B8>(
                        (AscendC::Reg::RegTensor<uint8_t>&)wLoad, (__ubuf__ uint8_t*&)params.weightInUbAddr,
                        aregWeightB8In);

                    AscendC::Reg::ShiftLeft(wShl, wLoad, wShlReg, preg);
                    AscendC::Reg::ShiftRight(wShr1, wShl, wShrReg, preg);
                    AscendC::Reg::And(wAnd, wShr1, wAndReg, preg);

                    AscendC::Reg::AddrReg aregWeightB8Out = AscendC::Reg::CreateAddrReg<uint8_t>(
                        loopKIdx, params.loopKDstStride, panelIdx, 16U * params.innerDstStride, vectorIdx,
                        params.innerDstStride);
                    AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(
                        (__ubuf__ uint8_t*&)params.weightOutUbAddr, (AscendC::Reg::RegTensor<uint8_t>&)wAnd,
                        aregWeightB8Out, preg);
                }
            }
        }
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyUb2L1(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        // 将交错输出中的当前槽收集为连续 NZ L1；跨过其他 UB 槽的向量。
        constexpr uint32_t VECTOR_BYTES = 256U;
        constexpr uint32_t BLOCK_BYTES = 32U;
        const uint32_t elements = tla::get<0, 1>(srcTensor.shape()) * C0_SIZE_B8 * tla::get<1, 0>(srcTensor.shape()) *
                                  tla::get<1, 1>(srcTensor.shape());
        AscendC::DataCopyParams dataCopyParams(elements / VECTOR_BYTES, VECTOR_BYTES / BLOCK_BYTES,
                                               (UB_OUTPUT_STAGES - 1U) * VECTOR_BYTES / BLOCK_BYTES, 0);
        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        AscendC::DataCopy(dstTensor.data()[dstOffset], srcTensor.data(), dataCopyParams);
    }

    static constexpr int32_t C0_SIZE_B8 = 32;

    static constexpr uint32_t E2M1_SHIFT_RIGHT_SIZE = 0x2;
    static constexpr uint32_t E2M1_AND_MASK = 0x9C;
    static constexpr uint32_t SHIFT_LEFT_SIZE = 0x4;

    static constexpr int32_t SYNC_MODE = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = Buffers::BFull;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = Buffers::BEmpty;

    static constexpr int64_t UB_INPUT_STAGES = 3;
    static constexpr int64_t UB_OUTPUT_STAGES = 2;
    static constexpr uint32_t UB_INPUT_BYTES = 32U * 1024U;
    static constexpr uint32_t UB_OUTPUT_BYTES = 64U * 1024U;
    static_assert(UB_INPUT_STAGES * UB_INPUT_BYTES + UB_OUTPUT_STAGES * UB_OUTPUT_BYTES <= ArchTag::UB_SIZE);

    bool active_ = false;
    uint32_t l1BListId{0};
    uint32_t ubInputListId{0};
    uint32_t ubOutputListId{0};
    int32_t ubInputEventList[UB_INPUT_STAGES];
    int32_t ubOutputEventList[UB_OUTPUT_STAGES];

    AscendC::LocalTensor<ElementIn> ubCastInTensor[UB_INPUT_STAGES];
    AscendC::LocalTensor<ElementOut> ubCastOutTensor[UB_OUTPUT_STAGES];
    AscendC::LocalTensor<ElementOut> l1BTensorList[L1B_STAGES];
};
}  // namespace Catlass::Gemm::Block

#endif
