// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include "kernel_operator.h"
#include "tla/tensor.hpp"
#include <type_traits>
#include "kernels/mega_moe_urma/catlass_gmm/mega_moe_grouped_matmul.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_route_views.hpp"

// Continuous routed matmul and paired-UB FIX output.

namespace UrmaMegaMoeImpl::GmmKernel {
// Pinned CATLASS 2b4bd7c implements only NO_QUANT for L0C->UB. This adapter
// follows its NO_SPLIT stride/subblock handling, but preserves the existing
// W4 GM-output PER_TENSOR *64 restoration before the BF16 cast.
constexpr AscendC::FixpipeConfig kPairedUbFixConfig{AscendC::CO2Layout::ROW_MAJOR, true};
template <class TensorL0C>
__aicore__ inline void StoreUb(const TensorL0C& src, uint32_t rows, uint32_t columns, uint8_t unitFlag)
{
    using Accumulator = typename TensorL0C::Element;
    static_assert(std::is_same_v<Accumulator, float>);
    AscendC::LocalTensor<bfloat16_t> dst(AscendC::TPosition::VECCALC, 0U, 256U * 256U);
    AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p{};
    p.mSize = rows;
    p.nSize = columns;
    p.srcStride = tla::get<1, 1>(src.stride()) / tla::get<0, 0>(src.stride());
    p.dstStride = 256U;
    p.quantPre = ::QuantMode_t::QF322BF16_PRE;
    // Bit representation of float(64), identical to CATLASS PER_TENSOR's
    // static_cast<uint64_t>(*reinterpret_cast<int32_t*>(&params.scale)).
    p.deqScalar = 0x42800000ULL;
    p.reluEn = false;
    p.unitFlag = unitFlag;
    p.dualDstCtl = 0U;
    p.subBlockId = 1U;
    const auto offset = src.layout()(src.coord());
    AscendC::Fixpipe<bfloat16_t, Accumulator, kPairedUbFixConfig>(dst, src.data()[offset], p);
}
}  // namespace UrmaMegaMoeImpl::GmmKernel

namespace MegaMoeUrma {

// One physical pipeline owns every L1/L0 slot and AIC/AIV0 credit for both
// projections. Updating the expert or stage must never reset those indices.
// Only GMM1 gathers A; both stages use one continuous Unit Flag output.
struct ContinuousComputeRows {
    static constexpr bool kGatherInput = true;
    static constexpr bool kScatterOutput = false;
    static constexpr bool kMayOutputToUb = true;
    struct CachedGatherSeg {
        uint64_t receiveRow;
        uint32_t tileRow;
        uint32_t rows;
    };
    GM_ADDR inputX = nullptr;
    uint32_t inputStride = 0U;
    uint32_t gatherSegCount = 0U;
    bool gather = true;
    bool storeToUb = false;
    CachedGatherSeg gatherSegs[kWorld]{};
    template <class TensorL0C>
    __aicore__ inline void StoreUb(const TensorL0C& source, uint32_t rows, uint32_t columns) const
    {
        UrmaMegaMoeImpl::GmmKernel::StoreUb(source, rows, columns, 0b11);
    }

    __aicore__ inline void GatherDirect(AscendC::LocalTensor<uint8_t>& output, uint32_t alignedM, uint32_t tileBegin,
                                        uint32_t tileRows, uint32_t columnBegin, uint32_t columns) const
    {
        AscendC::GlobalTensor<uint8_t> input;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(inputX));
        if (gather) {
            for (uint32_t i = 0U; i < gatherSegCount; ++i) {
                const auto& seg = gatherSegs[i];
                const auto part =
                    UrmaMegaMoeImpl::GmmKernel::SegmentedRows::Intersect(seg.tileRow, seg.rows, tileBegin, tileRows);
                if (part.rows == 0U) continue;
                AscendC::Nd2NzParams params{};
                params.ndNum = 1U;
                params.nValue = part.rows;
                params.dValue = columns;
                params.srcNdMatrixStride = 0U;
                params.srcDValue = inputStride;
                params.dstNzC0Stride = alignedM;
                params.dstNzNStride = 1U;
                params.dstNzMatrixStride = 0U;
                const auto offset = UrmaMegaMoeImpl::GmmKernel::SegmentedRows::AOffset(part.tileRow, 0U, tileRows);
                const uint64_t sourceRow = seg.receiveRow + part.segmentRow;
                AscendC::DataCopy(output[offset], input[sourceRow * inputStride + columnBegin], params);
            }
            return;
        }
        AscendC::Nd2NzParams params{};
        params.ndNum = 1U;
        params.nValue = tileRows;
        params.dValue = columns;
        params.srcDValue = inputStride;
        params.dstNzC0Stride = alignedM;
        params.dstNzNStride = 1U;
        AscendC::DataCopy(output, input[static_cast<uint64_t>(tileBegin) * inputStride + columnBegin], params);
    }

    template <class TensorL1>
    __aicore__ inline void Gather(TensorL1& dst, uint32_t tileBegin, uint32_t tileRows, uint32_t columnBegin,
                                  uint32_t columns) const
    {
        auto output = dst.data().template ReinterpretCast<uint8_t>();
        const uint32_t c0Stride = tla::get<1, 1>(dst.stride()) / 32U;
        GatherDirect(output, c0Stride, tileBegin, tileRows, columnBegin, columns);
    }
};

template <class Config>
class ContinuousMatmul
    : private UrmaMegaMoeImpl::GmmKernel::detail::A8W4MatmulPipeline<Config, false, ContinuousComputeRows> {
    using Pipeline = UrmaMegaMoeImpl::GmmKernel::detail::A8W4MatmulPipeline<Config, false, ContinuousComputeRows>;
    bool gateUp_ = false;
    bool fused_ = false;
    uint32_t halfN_ = 0U;

public:
    using Pipeline::Begin;
    using Pipeline::End;
    using Pipeline::PauseForLowL1;
    using Pipeline::ResumeFromLowL1;
    using Pipeline::SetBypassWeightL2;
    using Pipeline::SetRowIO;
    using Pipeline::MutableRowIO;

    template <class Problem>
    __aicore__ inline void UpdateProblem(const Problem& config, const UrmaMegaMoeImpl::GMMAddrInfo& addr, bool gmm1)
    {
        fused_ = gmm1 && Problem::FUSED_GATE_UP;
        Pipeline::UpdateProblem(config, addr, gmm1 ? addr.gmm1OutGlobal : addr.gmm2OutGlobal);
        gateUp_ = gmm1;
        halfN_ = config.outputN;
    }

    __aicore__ inline void Compute(uint32_t m, uint32_t n, uint32_t rows, uint32_t columns,
                                   uint64_t aCacheTag = UINT64_MAX, uint32_t nextN = UINT32_MAX)
    {
        if (fused_) {
            // n/columns describe the logical gate (and up) width. The packed
            // weight columns and physical result contain both adjacent halves.
            const uint32_t nextWeightN = (nextN != UINT32_MAX) ? (nextN * 2U) : UINT32_MAX;
            Pipeline::ComputeProjection(m, n * 2U, rows, columns * 2U, n * 2U, aCacheTag, nextWeightN);
        } else {
            const uint32_t nextWeightN = gateUp_ ? UINT32_MAX : nextN;
            Pipeline::ComputeProjection(m, n, rows, columns, n, aCacheTag, nextWeightN);
            if (gateUp_) Pipeline::ComputeProjection(m, n + halfN_, rows, columns, n + halfN_, aCacheTag);
        }
    }

    __aicore__ inline void Dequantize(uint32_t n, uint32_t rows, uint32_t columns)
    {
        if (fused_)
            Pipeline::DequantizeWeight(n * 2U, rows, columns * 2U);
        else {
            Pipeline::DequantizeWeight(n, rows, columns);
            if (gateUp_) Pipeline::DequantizeWeight(n + halfN_, rows, columns);
        }
    }

    template <class MidKSubmit, class MidKComplete>
    __aicore__ inline void Dequantize(uint32_t n, uint32_t rows, uint32_t columns, MidKSubmit&& midKSubmit,
                                      MidKComplete&& midKComplete)
    {
        if (fused_)
            Pipeline::DequantizeWeight(n * 2U, rows, columns * 2U, midKSubmit, midKComplete);
        else {
            Pipeline::DequantizeWeight(n, rows, columns, midKSubmit, midKComplete);
            if (gateUp_) Pipeline::DequantizeWeight(n + halfN_, rows, columns);
        }
    }
};

}  // namespace MegaMoeUrma
