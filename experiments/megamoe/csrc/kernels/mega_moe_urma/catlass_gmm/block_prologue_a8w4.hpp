// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026
#ifndef MEGA_MOE_CATLASS_BLOCK_PROLOGUE_A8W4_HPP
#define MEGA_MOE_CATLASS_BLOCK_PROLOGUE_A8W4_HPP

#include "kernels/mega_moe_common/catlass_gmm/resource.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/a8w4_k_plan.hpp"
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
struct MegaMoeBlockPrologueA8W4 {
public:
    using DispatchPolicy = MxA8W4Prologue<ArchTag, L1B_STAGES_>;
    using Buffers = UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources;
    using ElementIn = typename InType_::Element;
    using ElementOut = typename OutType_::Element;
    using LayoutIn = typename InType_::Layout;
    using LayoutOut = typename OutType_::Layout;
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

    static_assert(std::is_same_v<LayoutIn, layout::Weight4BitnZ>, "MegaMoE requires packed NZ weights");
    static_assert(tla::get<1>(TileShapeL1{}) * tla::get<2>(TileShapeL1{}) <= 64 * 1024,
                  "Single-AIV weight output exceeds its UB stage");
    static_assert(L1B_STAGES == Buffers::BStages, "AIC/AIV0 B stages must match");

    struct NoMidKHook {
        CATLASS_DEVICE void operator()() const {}
    };

    CATLASS_DEVICE
    MegaMoeBlockPrologueA8W4(const Params& params, bool activate = true) : resource_(&params.resource)
    {
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            // Assign L1/L0A/L0B space for each stages
            l1BTensorList[i] =
                params.resource.l1Buf.template GetBufferByByte<ElementOut>(Buffers::BBase + i * Buffers::BBytes);
        }
        // Four 16KiB FP4 inputs and three 32KiB FP8 outputs use independent
        // cursors/credits. Contiguous 32KiB output stages enable single-burst UB->L1 DMA.
        for (uint32_t i = 0; i < UB_INPUT_STAGES; ++i) {
            ubCastInTensor[i] = params.resource.ubBuf.template GetBufferByByte<ElementIn>(i * UB_INPUT_BYTES);
            ubInputEventList[i] = i;
        }
        for (uint32_t i = 0; i < UB_OUTPUT_STAGES; ++i) {
            ubCastOutTensor[i] = params.resource.ubBuf.template GetBufferByByte<ElementOut>(
                UB_INPUT_STAGES * UB_INPUT_BYTES + i * UB_OUTPUT_BYTES);
            ubOutputEventList[i] = i;
        }
        if (activate) {
            Activate(false, false);
        }
    }

    CATLASS_DEVICE
    void Activate(bool dualAiv = false, bool highUb = false)
    {
        if (active_ || (!dualAiv && AscendC::GetSubBlockIdx() != 0)) {
            return;
        }
        l1BListId = ubInputListId = ubOutputListId = 0;
        const uint32_t ubBase = highUb ? (128U * 1024U) : 0U;
        ubInputStages_ = highUb ? 3U : UB_INPUT_STAGES;
        ubOutputStages_ = highUb ? 2U : UB_OUTPUT_STAGES;
        const int32_t evBase = highUb ? 4 : 0;
        for (uint32_t i = 0; i < ubInputStages_; ++i) {
            ubCastInTensor[i] = resource_->ubBuf.template GetBufferByByte<ElementIn>(ubBase + i * UB_INPUT_BYTES);
            ubInputEventList[i] = evBase + static_cast<int32_t>(i);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[i]);
        }
        const uint32_t outBase = ubBase + ubInputStages_ * UB_INPUT_BYTES;
        for (uint32_t i = 0; i < ubOutputStages_; ++i) {
            ubCastOutTensor[i] = resource_->ubBuf.template GetBufferByByte<ElementOut>(outBase + i * UB_OUTPUT_BYTES);
            ubOutputEventList[i] = evBase + static_cast<int32_t>(i);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[i]);
        }
        active_ = true;
    }

    CATLASS_DEVICE
    void Deactivate()
    {
        if (!active_) {
            return;
        }
        for (uint32_t i = 0; i < ubInputStages_; ++i)
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[i]);
        for (uint32_t i = 0; i < ubOutputStages_; ++i)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[i]);
        active_ = false;
    }

    CATLASS_DEVICE
    ~MegaMoeBlockPrologueA8W4()
    {
        Deactivate();
    }

    template <class TensorBIn, class ActualBlockShape, class MidKSubmit = NoMidKHook, class MidKComplete = NoMidKHook>
    CATLASS_DEVICE void operator()(const TensorBIn& bGlobal, const ActualBlockShape& actualBlockShape,
                                   const Params& params, bool allowDynamicB = false, bool dualAiv = false,
                                   MidKSubmit&& midKSubmit = NoMidKHook{}, MidKComplete&& midKComplete = NoMidKHook{})
    {
        uint32_t kSize = tla::get<0>(params.layoutPrologueB.originShape());
        const auto kPlan =
            UrmaMegaMoeImpl::GmmKernel::MakeA8W4KPlan(actualBlockShape.m(), actualBlockShape.n(), allowDynamicB);
        const uint32_t kL1Size = kPlan.kb;
        const uint32_t halfK = kL1Size / 2U;
        const uint32_t kGmLoop = CeilDiv(kSize, kL1Size);

        const uint32_t sub = AscendC::GetSubBlockIdx();
        if (!dualAiv && sub != 0U) {
            return;
        }
        const uint32_t nCols = actualBlockShape.n();
        if (!dualAiv && kGmLoop > 0U && kL1Size == 2U * halfK && (kSize % kL1Size == 0U) && (halfK % 32U == 0U) &&
            (nCols % 16U == 0U) && (ubInputStages_ >= 3U)) {
            // Single-AIV0 fast path: PF_DEPTH=2 MTE2 lookahead + hoisted DMA/VF params + 4x unrolled VF.
            constexpr uint32_t PF_DEPTH = 2U;
            const uint32_t totalHalfChunks = kGmLoop * 2U;
            auto gm0 = GetTile(bGlobal, tla::MakeCoord(0, 0), tla::MakeShape(halfK, nCols));
            auto gm1 = GetTile(bGlobal, tla::MakeCoord(halfK, 0), tla::MakeShape(halfK, nCols));
            auto layoutCastIn0 = tla::MakeLayout<ElementOut, layout::Weight4BitnZ>(halfK, nCols);
            auto layoutL1 = tla::MakeLayout<ElementOut, LayoutOut>(kL1Size, nCols);

            AscendC::DataCopyExtParams repeatParams{};
            repeatParams.blockCount = tla::get<0, 1>(gm0.shape());
            repeatParams.blockLen = tla::get<0, 1>(layoutCastIn0.stride()) >> 1;
            repeatParams.srcStride = (tla::get<0, 1>(gm0.stride()) - tla::get<0, 1>(layoutCastIn0.stride())) >> 1;
            repeatParams.dstStride = 0U;
            AscendC::DataCopyPadExtParams<ElementIn> padParams{};

            int64_t curSrcOff = static_cast<int64_t>(gm0.layout()(gm0.coord()));
            const int64_t chunkSrcStep = static_cast<int64_t>(gm1.layout()(gm1.coord())) - curSrcOff;
            const auto bData = bGlobal.data();

            const uint32_t l1HalfOff = static_cast<uint32_t>(layoutL1(tla::MakeCoord(halfK, 0)));
            const uint32_t chunkOutElems = halfK * nCols;
            AscendC::DataCopyParams mte3Params(1U, chunkOutElems / 32U, 0U, 0U);

            VfParamsNz vfParams{};
            vfParams.loopKNum = tla::get<0, 1>(layoutCastIn0.shape());
            vfParams.nRealSizeAlign = tla::get<1, 1>(layoutCastIn0.shape()) * AscendC::BLOCK_CUBE;
            vfParams.innerDstStride = AscendC::GetVecLen();
            vfParams.innerLoopNum = (vfParams.nRealSizeAlign * tla::get<0, 0>(layoutCastIn0.shape())) /
                                    static_cast<uint64_t>(AscendC::GetVecLen());
            vfParams.loopKDstStride = vfParams.innerLoopNum * vfParams.innerDstStride;

            uint32_t pfInSlot = ubInputListId;
            for (uint32_t p = 0U; p < PF_DEPTH && p < totalHalfChunks; ++p) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[pfInSlot]);
                AscendC::DataCopyPad(ubCastInTensor[pfInSlot], bData[curSrcOff], repeatParams, padParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ubInputEventList[pfInSlot]);
                curSrcOff += chunkSrcStep;
                pfInSlot = (pfInSlot + 1U == ubInputStages_) ? 0U : (pfInSlot + 1U);
            }

            for (uint32_t c = 0U; c < totalHalfChunks; ++c) {
                if (c + PF_DEPTH < totalHalfChunks) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[pfInSlot]);
                    AscendC::DataCopyPad(ubCastInTensor[pfInSlot], bData[curSrcOff], repeatParams, padParams);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ubInputEventList[pfInSlot]);
                    curSrcOff += chunkSrcStep;
                    pfInSlot = (pfInSlot + 1U == ubInputStages_) ? 0U : (pfInSlot + 1U);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ubInputEventList[ubInputListId]);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[ubOutputListId]);

                vfParams.weightInUbAddr = (__ubuf__ ElementIn*)ubCastInTensor[ubInputListId].GetPhyAddr();
                vfParams.weightOutUbAddr = (__ubuf__ ElementOut*)ubCastOutTensor[ubOutputListId].GetPhyAddr();
                RegComputeNz<int, int>(vfParams);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubOutputEventList[ubOutputListId]);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[ubInputListId]);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubOutputEventList[ubOutputListId]);
                const uint32_t subChunk = c & 1U;
                if (subChunk == 0U) {
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + l1BListId);
                }
                AscendC::DataCopy(l1BTensorList[l1BListId][subChunk ? l1HalfOff : 0U],
                                  ubCastOutTensor[ubOutputListId], mte3Params);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[ubOutputListId]);

                ubInputListId = (ubInputListId + 1U == ubInputStages_) ? 0U : (ubInputListId + 1U);
                ubOutputListId = (ubOutputListId + 1U == ubOutputStages_) ? 0U : (ubOutputListId + 1U);
                if (subChunk == 1U) {
                    AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + l1BListId);
                    l1BListId = (l1BListId + 1U == L1B_STAGES) ? 0U : (l1BListId + 1U);
                }
            }
            return;
        }
        for (uint32_t kLoopIdx = 0; kLoopIdx < kGmLoop; ++kLoopIdx) {
            uint32_t actualK = Min(kL1Size, kSize - kLoopIdx * kL1Size);
            auto layout = tla::MakeLayout<ElementOut, LayoutOut>(kL1Size, actualBlockShape.n());
            auto tensorL1B = tla::MakeTensor(l1BTensorList[l1BListId], layout, Arch::PositionL1{});
            if (dualAiv) {
                const uint32_t offset = sub * halfK;
                if (offset < actualK) {
                    const uint32_t count = Min(halfK, actualK - offset);
                    auto gmTile = GetTile(bGlobal, tla::MakeCoord(kLoopIdx * kL1Size + offset, 0),
                                          tla::MakeShape(count, actualBlockShape.n()));
                    auto l1Tile =
                        GetTile(tensorL1B, tla::MakeCoord(offset, 0), tla::MakeShape(count, actualBlockShape.n()));
                    ProcessL1Nz(l1Tile, gmTile, true);
                    ubInputListId = (ubInputListId + 1U) % ubInputStages_;
                    ubOutputListId = (ubOutputListId + 1U) % ubOutputStages_;
                } else {
                    AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + l1BListId);
                }
                AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + l1BListId);
                l1BListId = (l1BListId + 1U) % L1B_STAGES;
                if (kLoopIdx == 6U) {
                    midKSubmit();
                } else if (kLoopIdx == 14U) {
                    midKComplete();
                }
            } else {
                for (uint32_t offset = 0; offset < actualK; offset += halfK) {
                    const uint32_t count = Min(halfK, actualK - offset);
                    auto gmTile = GetTile(bGlobal, tla::MakeCoord(kLoopIdx * kL1Size + offset, 0),
                                          tla::MakeShape(count, actualBlockShape.n()));
                    auto l1Tile =
                        GetTile(tensorL1B, tla::MakeCoord(offset, 0), tla::MakeShape(count, actualBlockShape.n()));
                    ProcessL1Nz(l1Tile, gmTile, offset == 0U);
                    ubInputListId = (ubInputListId + 1U) % ubInputStages_;
                    ubOutputListId = (ubOutputListId + 1U) % ubOutputStages_;
                }
                // Publish only after both halves are stored in the same L1 B slot.
                AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + l1BListId);
                l1BListId = (l1BListId + 1U) % L1B_STAGES;
            }
        }
        if (dualAiv) {
            if (kGmLoop <= 6U) midKSubmit();
            if (kGmLoop <= 14U) midKComplete();
        }
    }

    template <class TensorOut, class TensorIn>
    __aicore__ inline void ProcessL1Nz(const TensorOut& tensorOut, const TensorIn& tensorIn, bool firstHalf)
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

        CopyNzInWeightTensor(tensorCastIn, tensorIn);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ubInputEventList[ubInputListId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ubInputEventList[ubInputListId]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[ubOutputListId]);

        AntiQuantComputeNz(tensorCastOut, tensorCastIn);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubOutputEventList[ubOutputListId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubOutputEventList[ubOutputListId]);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ubInputEventList[ubInputListId]);

        if (firstHalf) {
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + l1BListId);
        }
        CopyUb2L1(tensorOut, tensorCastOut);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubOutputEventList[ubOutputListId]);
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyNzInWeightTensor(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        uint32_t blockCount = tla::get<0, 1>(srcTensor.shape());
        uint32_t blockLen = tla::get<0, 1>(dstTensor.stride()) >> 1;
        uint32_t srcStrideBytes = (tla::get<0, 1>(srcTensor.stride()) - tla::get<0, 1>(dstTensor.stride())) >> 1;
        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());
        AscendC::DataCopyExtParams repeatParams;
        repeatParams.blockCount = blockCount;
        repeatParams.blockLen = blockLen;
        repeatParams.srcStride = srcStrideBytes;
        repeatParams.dstStride = 0;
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
        params.innerDstStride = AscendC::GetVecLen();
        params.innerLoopNum = (params.nRealSizeAlign * tla::get<0, 0>(tensorCastIn.shape())) /
                              static_cast<uint64_t>(AscendC::GetVecLen());
        params.loopKDstStride = params.innerLoopNum * params.innerDstStride;

        RegComputeNz<TensorCastOut, TensorCastIn>(params);
    }

    template <class TensorCastOut, class TensorCastIn>
    CATLASS_DEVICE_SIMD_VF void RegComputeNz(VfParamsNz params)
    {
        const uint32_t vlen = AscendC::GetVecLen();
        const uint32_t halfV = vlen >> 1;
        const uint32_t totalIters = static_cast<uint32_t>(params.loopKNum) * params.innerLoopNum;
        const uint32_t quads = totalIters >> 2U;
        const uint32_t rem = totalIters & 3U;
        __ubuf__ uint8_t* src = reinterpret_cast<__ubuf__ uint8_t*>(params.weightInUbAddr);
        __ubuf__ uint8_t* dst = reinterpret_cast<__ubuf__ uint8_t*>(params.weightOutUbAddr);

        AscendC::Reg::RegTensor<int8_t> vShl04;
        AscendC::Reg::RegTensor<int8_t> vShr2;
        AscendC::Reg::RegTensor<int8_t> vMask9C;
        AscendC::Reg::RegTensor<int8_t> x0, x1, x2, x3;

        AscendC::Reg::MaskReg preg8 = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg preg16 = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();

        // 3-Op FP4(E2M1) -> FP8(E4M3) dequant (bit-exact with original 5-op), 4x unrolled
        // to halve vector store-unit conflicts while preserving raw IV in CreateAddrReg.
        AscendC::Reg::Duplicate<uint16_t, AscendC::Reg::MaskMergeMode::ZEROING>(
            reinterpret_cast<AscendC::Reg::RegTensor<uint16_t>&>(vShl04), static_cast<uint16_t>(0x0004U), preg16);
        AscendC::Reg::Duplicate<int8_t, AscendC::Reg::MaskMergeMode::ZEROING>(
            vShr2, static_cast<int8_t>(E2M1_SHIFT_RIGHT_SIZE), preg8);
        AscendC::Reg::Duplicate<int8_t, AscendC::Reg::MaskMergeMode::ZEROING>(
            vMask9C, static_cast<int8_t>(E2M1_AND_MASK), preg8);

        __ubuf__ uint8_t* s1 = src + halfV;
        __ubuf__ uint8_t* s2 = src + 2U * halfV;
        __ubuf__ uint8_t* s3 = src + 3U * halfV;
        __ubuf__ uint8_t* d1 = dst + vlen;
        __ubuf__ uint8_t* d2 = dst + 2U * vlen;
        __ubuf__ uint8_t* d3 = dst + 3U * vlen;

        for (uint32_t i = 0U; i < quads; ++i) {
            AscendC::Reg::AddrReg aIn = AscendC::Reg::CreateAddrReg<uint8_t>(0, 0, i, 2U * vlen);
            AscendC::Reg::AddrReg aOut = AscendC::Reg::CreateAddrReg<uint8_t>(0, 0, i, 4U * vlen);
            AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::LoadDist::DIST_US_B8>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x0), src, aIn);
            AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::LoadDist::DIST_US_B8>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x1), s1, aIn);
            AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::LoadDist::DIST_US_B8>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x2), s2, aIn);
            AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::LoadDist::DIST_US_B8>(
                reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x3), s3, aIn);

            AscendC::Reg::ShiftLeft(x0, x0, vShl04, preg8);
            AscendC::Reg::ShiftLeft(x1, x1, vShl04, preg8);
            AscendC::Reg::ShiftLeft(x2, x2, vShl04, preg8);
            AscendC::Reg::ShiftLeft(x3, x3, vShl04, preg8);

            AscendC::Reg::ShiftRight(x0, x0, vShr2, preg8);
            AscendC::Reg::ShiftRight(x1, x1, vShr2, preg8);
            AscendC::Reg::ShiftRight(x2, x2, vShr2, preg8);
            AscendC::Reg::ShiftRight(x3, x3, vShr2, preg8);

            AscendC::Reg::And(x0, x0, vMask9C, preg8);
            AscendC::Reg::And(x1, x1, vMask9C, preg8);
            AscendC::Reg::And(x2, x2, vMask9C, preg8);
            AscendC::Reg::And(x3, x3, vMask9C, preg8);

            AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(
                dst, reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x0), aOut, preg8);
            AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(
                d1, reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x1), aOut, preg8);
            AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(
                d2, reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x2), aOut, preg8);
            AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(
                d3, reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x3), aOut, preg8);
        }
        if (rem > 0U) {
            __ubuf__ uint8_t* srcTail = src + quads * 2U * vlen;
            __ubuf__ uint8_t* dstTail = dst + quads * 4U * vlen;
            for (uint32_t r = 0U; r < rem; ++r) {
                AscendC::Reg::AddrReg aIn = AscendC::Reg::CreateAddrReg<uint8_t>(0, 0, r, halfV);
                AscendC::Reg::AddrReg aOut = AscendC::Reg::CreateAddrReg<uint8_t>(0, 0, r, vlen);
                AscendC::Reg::LoadAlign<uint8_t, AscendC::Reg::LoadDist::DIST_US_B8>(
                    reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x0), srcTail, aIn);
                AscendC::Reg::ShiftLeft(x0, x0, vShl04, preg8);
                AscendC::Reg::ShiftRight(x0, x0, vShr2, preg8);
                AscendC::Reg::And(x0, x0, vMask9C, preg8);
                AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_NORM_B8>(
                    dstTail, reinterpret_cast<AscendC::Reg::RegTensor<uint8_t>&>(x0), aOut, preg8);
            }
        }
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyUb2L1(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        // Single contiguous burst from UB stage to NZ L1 slot.
        constexpr uint32_t BLOCK_BYTES = 32U;
        const uint32_t elements = tla::get<0, 1>(srcTensor.shape()) * C0_SIZE_B8 * tla::get<1, 0>(srcTensor.shape()) *
                                  tla::get<1, 1>(srcTensor.shape());
        AscendC::DataCopyParams dataCopyParams(1U, elements / BLOCK_BYTES, 0U, 0U);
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

    // Single-AIV0 5+5 deep UB pipeline (5x16KiB FP4 + 5x32KiB FP8 = 240KiB <= 248KiB usable UB).
    static constexpr uint32_t UB_INPUT_STAGES = 5U, UB_OUTPUT_STAGES = 5U;
    static constexpr uint32_t UB_INPUT_BYTES = 16U * 1024U, UB_OUTPUT_BYTES = 32U * 1024U;
    static_assert(UB_INPUT_STAGES * UB_INPUT_BYTES + UB_OUTPUT_STAGES * UB_OUTPUT_BYTES <= 240U * 1024U);
    static_assert(128U * 1024U + 3U * UB_INPUT_BYTES + 2U * UB_OUTPUT_BYTES <= 240U * 1024U);
    MegaMoeResource* resource_ = nullptr;
    bool active_ = false;
    uint32_t ubInputStages_ = UB_INPUT_STAGES, ubOutputStages_ = UB_OUTPUT_STAGES;
    uint32_t l1BListId{0}, ubInputListId{0}, ubOutputListId{0};
    int32_t ubInputEventList[UB_INPUT_STAGES], ubOutputEventList[UB_OUTPUT_STAGES];
    AscendC::LocalTensor<ElementIn> ubCastInTensor[UB_INPUT_STAGES];
    AscendC::LocalTensor<ElementOut> ubCastOutTensor[UB_OUTPUT_STAGES];
    AscendC::LocalTensor<ElementOut> l1BTensorList[L1B_STAGES];
};
}  // namespace Catlass::Gemm::Block

#endif
