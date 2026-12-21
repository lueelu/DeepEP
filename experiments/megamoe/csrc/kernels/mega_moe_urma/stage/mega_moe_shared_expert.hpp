// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cstdint>
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_common/catlass_gmm/mega_moe_mx_matmul.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/mega_moe_bf16_matmul.hpp"
#include "kernel_operator.h"
#include "kernels/mega_moe_urma/stage/mega_moe_gmm.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_completion.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_timer.hpp"

// Shared-expert task layout, matmul, activation and final addition.

namespace MegaMoeUrma {
#if defined(__NPU_DEVICE__)
#define SHARED_INLINE __aicore__ inline
#else
#define SHARED_INLINE inline
#endif
SHARED_INLINE constexpr uint32_t SharedTileM(uint32_t bs)
{
    return bs <= 256U ? 128U : 256U;
}
SHARED_INLINE constexpr uint32_t SharedGroupCount(uint32_t bs)
{
    const uint32_t stm = SharedTileM(bs);
    return (bs + stm - 1U) / stm;
}
SHARED_INLINE constexpr uint32_t SharedGmm2CoreQuota(uint32_t c, uint32_t cubeCores, uint32_t r1, uint32_t g2Total,
                                                     uint32_t kEff)
{
    if (r1 == 0U) {
        return g2Total / cubeCores + (c < (g2Total % cubeCores) ? 1U : 0U);
    }
    const uint32_t lightN = cubeCores - r1;
    const uint32_t catchup = lightN * kEff;
    if (g2Total <= catchup) {
        if (c < r1) return 0U;
        const uint32_t idx = c - r1;
        return g2Total / lightN + (idx < (g2Total % lightN) ? 1U : 0U);
    }
    const uint32_t rem = g2Total - catchup;
    const uint32_t q = rem / cubeCores;
    const uint32_t r2 = rem % cubeCores;
    const uint32_t ord = (c >= r1) ? (c - r1) : (lightN + c);
    return (c >= r1 ? kEff : 0U) + q + (ord < r2 ? 1U : 0U);
}
SHARED_INLINE uint32_t SharedGmm2WaveTask(uint32_t core, uint32_t idx, uint32_t cubeCores, uint32_t g1Total,
                                          uint32_t g2Total, uint32_t hidden, uint32_t sharedIntermediate)
{
    const uint32_t r1 = g1Total % cubeCores;
    const uint32_t lightN = cubeCores - r1;
    const uint32_t kRaw = (hidden + sharedIntermediate / 2U) / sharedIntermediate;
    const uint32_t kEff = kRaw > 0U ? kRaw : 1U;
    uint32_t maxQ = 0U;
    for (uint32_t c = 0U; c < cubeCores; ++c) {
        const uint32_t q = SharedGmm2CoreQuota(c, cubeCores, r1, g2Total, kEff);
        if (q > maxQ) maxQ = q;
    }
    const uint32_t myQ = SharedGmm2CoreQuota(core, cubeCores, r1, g2Total, kEff);
    const uint32_t round = maxQ - myQ + idx;
    const uint32_t thresh = maxQ - round;
    const uint32_t myOrd = (r1 == 0U) ? core : ((core >= r1) ? (core - r1) : (lightN + core));
    uint32_t base = 0U;
    uint32_t pos = 0U;
    for (uint32_t ord = 0U; ord < cubeCores; ++ord) {
        const uint32_t c = (r1 == 0U) ? ord : ((ord < lightN) ? (r1 + ord) : (ord - lightN));
        const uint32_t q = SharedGmm2CoreQuota(c, cubeCores, r1, g2Total, kEff);
        if (q > thresh) base += q - thresh;
        if (ord < myOrd && q >= thresh) ++pos;
    }
    return base + pos;
}
SHARED_INLINE uint32_t SharedGmm2MyCount(uint32_t core, uint32_t cubeCores, uint32_t g1Total, uint32_t g2Total,
                                         uint32_t hidden, uint32_t sharedIntermediate)
{
    const uint32_t r1 = g1Total % cubeCores;
    const uint32_t kRaw = (hidden + sharedIntermediate / 2U) / sharedIntermediate;
    const uint32_t kEff = kRaw > 0U ? kRaw : 1U;
    return SharedGmm2CoreQuota(core, cubeCores, r1, g2Total, kEff);
}
SHARED_INLINE constexpr uint32_t SharedTaskCount(uint32_t bs, uint32_t intermediate)
{
    return ((bs + 255U) / 256U) * (intermediate / 256U) * 2U;
}
SHARED_INLINE constexpr uint32_t SharedOwnedTasks(uint32_t total, uint32_t worker, uint32_t cubeCores = kAic)
{
    return worker < total ? (total - 1U - worker) / cubeCores + 1U : 0U;
}
struct SharedTask {
    uint32_t group, tile, slice;
};
SHARED_INLINE constexpr SharedTask SharedTaskAt(uint32_t task, uint32_t intermediate)
{
    const uint32_t n = intermediate / 256U;
    return {task / (n * 2U), (task / 2U) % n, task % 2U};
}
constexpr uint32_t kSharedMaxOwnedTasks = SharedOwnedTasks(SharedTaskCount(kMaxTokensPerRank, 16384U), 0U, kMinAic);
constexpr uint32_t kSharedDoneWords = (kSharedMaxOwnedTasks + 63U) / 64U;
static_assert(kSharedMaxOwnedTasks == 512U && kSharedDoneWords == 8U);
#undef SHARED_INLINE
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
// Shared-only FP8xFP8. Supports both contiguous ND [N,K] (interpreted as
// column-major [K,N]) and FRACTAL_NZ [K,N] (Catlass::layout::nZ).
// AIC loads B directly; no AIV0 prologue or UB mailbox.
// One context lives across all tiles/groups in a shared GMM, with UnitFlag.
template <bool First, bool WeightNz = false>
class SharedMxGmm {
    using Arch = Catlass::Arch::Ascend950;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using BLayout = std::conditional_t<WeightNz, Catlass::layout::nZ, Catlass::layout::ColumnMajor>;
    using F = fp8_e4m3fn_t;
    using S = fp8_e8m0_t;
    using C = bfloat16_t;
    using SA = decltype(tla::MakeMxScaleLayout<S, Row, false>(uint32_t{}, uint32_t{}));
    using SB = decltype(tla::MakeMxScaleLayout<S, Col, true>(uint32_t{}, uint32_t{}));
    using Copy = Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, F, Row, F, BLayout, S, SA, S, SB, C, Row, void>;
    // Bump L1_SCALE_FACTOR_K from 2 -> 20 (5120 K, 416KiB <= 512KiB L1) to eliminate 8x ScaleB reload on ND path.
    using Policy = Catlass::Gemm::MmadMx<Arch, true, 20, 1, false, 2, 2, 2, 2>;
    using L1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
    using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
    using Block = Catlass::Gemm::Block::MegaMoeBlockMmadMx<Policy, L1, L0, F, F, C, void, Copy>;
    Catlass::Gemm::Block::MegaMoeResource resource_;
    Block block_;
    UrmaMegaMoeImpl::GMMAddrInfo addr_{};
    uint32_t m_ = 0, n_ = 0, k_ = 0, scaleK_ = 0;
    template <class Element, class Layout>
    __aicore__ inline auto View(GM_ADDR p, const Layout& layout)
    {
        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(p));
        return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
    }
    __aicore__ inline void Projection(uint32_t m, uint32_t n, uint32_t rows, uint32_t columns)
    {
        auto av = View<F>(addr_.aGlobal, tla::MakeLayout<F, Row>(m_, k_));
        auto bv = View<F>(addr_.bGlobal, tla::MakeLayout<F, BLayout>(k_, n_));
        auto sav = View<S>(addr_.aScaleGlobal, tla::MakeMxScaleLayout<S, Row, false>(m_, scaleK_));
        auto sbv = View<S>(addr_.bScaleGlobal, tla::MakeMxScaleLayout<S, Col, true>(scaleK_, n_));
        auto cv = View<C>(First ? addr_.gmm1OutGlobal : addr_.gmm2OutGlobal, tla::MakeLayout<C, Row>(m_, n_));
        auto a = tla::GetTile(av, tla::MakeCoord(m, 0), tla::MakeShape(rows, k_));
        auto b = tla::GetTile(bv, tla::MakeCoord(0, n), tla::MakeShape(k_, columns));
        auto sa = tla::GetTile(sav, tla::MakeCoord(m, 0), tla::MakeShape(rows, scaleK_));
        auto sb = tla::GetTile(sbv, tla::MakeCoord(0, n), tla::MakeShape(scaleK_, columns));
        auto c = tla::GetTile(cv, tla::MakeCoord(m, n), tla::MakeShape(rows, columns));
        block_(a, b, c, Catlass::GemmCoord{rows, columns, k_}, sa, sb);
    }

public:
    __aicore__ inline SharedMxGmm() : block_(resource_) {}
    template <class Problem>
    __aicore__ inline void UpdateProblem(const Problem& p, const UrmaMegaMoeImpl::GMMAddrInfo& addr)
    {
        m_ = p.m;
        n_ = p.n;
        k_ = p.k;
        scaleK_ = p.scaleK;
        addr_ = addr;
    }
    __aicore__ inline void Begin() {}
    __aicore__ inline void Compute(uint32_t m, uint32_t n, uint32_t rows, uint32_t cols)
    {
        Projection(m, n, rows, cols);
        if constexpr (First) Projection(m, n + n_ / 2U, rows, cols);
    }
    __aicore__ inline void ComputeHalf(uint32_t m, uint32_t n, uint32_t rows, uint32_t cols)
    {
        Projection(m, n, rows, cols);
    }
    __aicore__ inline void End(bool = false)
    {
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
    }
};

// Zero-TLA Hoisted Direct FP8-NZ Shared Engine: K_STEP=256, L0_K=128, 2x40KiB DB Full-K ScaleB
// (K_SB=5120), 2x16KiB DB ScaleA (K_SA=2048), cross-tile pipelined MTE2/MTE1/M/FIX.
template <bool First>
class SharedMxGmm<First, true> {
    using Arch = Catlass::Arch::Ascend950;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using F = fp8_e4m3fn_t;
    using S = fp8_e8m0_t;
    using C = bfloat16_t;
    using SA = decltype(tla::MakeMxScaleLayout<S, Row, false>(uint32_t{}, uint32_t{}));
    using SB = decltype(tla::MakeMxScaleLayout<S, Col, true>(uint32_t{}, uint32_t{}));
    using Copy = Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, F, Row, F, Catlass::layout::nZ, S, SA, S, SB, C, Row, void>;

    static constexpr uint32_t K_STEP = 256U;
    static constexpr uint32_t L0_K = 128U;
    static constexpr uint32_t K_SA = 2048U;
    static constexpr uint32_t K_SB = 5120U;

    Catlass::Gemm::Block::MegaMoeResource resource_;
    AscendC::LocalTensor<F> l1A_[2], l1B_[2];
    AscendC::LocalTensor<S> l1SA_[2], l1SB_[2];
    AscendC::LocalTensor<AscendC::mx_fp8_e4m3_t> l0A_[2], l0B_[2];
    AscendC::LocalTensor<float> l0C_;
    UrmaMegaMoeImpl::GMMAddrInfo addr_{};
    uint32_t m_ = 0U, n_ = 0U, k_ = 0U, scaleK_ = 0U;
    uint32_t abSlot_ = 0U, saSlot_ = 0U, sbSlot_ = 0U, l0Id_ = 0U;
    bool active_ = false;

    __aicore__ inline void Activate()
    {
        if constexpr (g_coreType != AscendC::AIC) return;
        if (active_) return;
        abSlot_ = saSlot_ = sbSlot_ = l0Id_ = 0U;
        AscendC::SetMMLayoutTransform(true);
        for (int32_t e = 0; e < 6; ++e) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(e);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(1);
        active_ = true;
    }

    __aicore__ inline void Deactivate()
    {
        if constexpr (g_coreType != AscendC::AIC) return;
        if (!active_) return;
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
        AscendC::SetMMLayoutTransform(false);
        for (int32_t e = 0; e < 6; ++e) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(e);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(1);
        active_ = false;
    }

    __aicore__ inline void Projection(uint32_t m, uint32_t n, uint32_t rows, uint32_t columns)
    {
        if constexpr (g_coreType != AscendC::AIC) return;
        Activate();
        const uint32_t alignedM = (rows + 15U) / 16U * 16U;
        const uint32_t scFull = k_ / 32U;

        AscendC::GlobalTensor<F> gmA, gmB;
        AscendC::GlobalTensor<S> gmSA, gmSB;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ F*>(addr_.aGlobal));
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ F*>(addr_.bGlobal));
        gmSA.SetGlobalBuffer(reinterpret_cast<__gm__ S*>(addr_.aScaleGlobal));
        gmSB.SetGlobalBuffer(reinterpret_cast<__gm__ S*>(addr_.bScaleGlobal));

        auto loadAB = [&](uint32_t slot, uint32_t kStart) __aicore__ {
            const uint32_t kAct = (k_ - kStart < K_STEP) ? (k_ - kStart) : K_STEP;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
            AscendC::Nd2NzParams pA{};
            pA.ndNum = 1U;
            pA.nValue = rows;
            pA.dValue = kAct;
            pA.srcDValue = k_;
            pA.dstNzC0Stride = alignedM;
            pA.dstNzNStride = 1U;
            AscendC::DataCopy(l1A_[slot], gmA[static_cast<uint64_t>(m) * k_ + kStart], pA);

            AscendC::DataCopyParams pB{};
            pB.blockCount = static_cast<uint16_t>(kAct / 32U);
            pB.blockLen = static_cast<uint16_t>(columns);
            pB.srcStride = static_cast<uint16_t>(n_ - columns);
            pB.dstStride = 0U;
            AscendC::DataCopy(l1B_[slot], gmB[static_cast<uint64_t>(kStart) * n_ + static_cast<uint64_t>(n) * 32ULL], pB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
        };
        auto loadSA = [&](uint32_t slot, uint32_t kStart) __aicore__ {
            const uint32_t kAct = (k_ - kStart < K_SA) ? (k_ - kStart) : K_SA;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(2 + slot);
            AscendC::Dn2NzParams p{};
            p.dnNum = 1U;
            p.nValue = kAct / 64U;
            p.dValue = rows;
            p.srcDValue = scFull / 2U;
            p.dstNzC0Stride = kAct / 64U;
            p.dstNzNStride = 1U;
            AscendC::DataCopy(l1SA_[slot].template ReinterpretCast<half>(),
                              gmSA[static_cast<uint64_t>(m) * scFull + (kStart / 32U)].template ReinterpretCast<half>(), p);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2 + slot);
        };
        auto loadSB = [&](uint32_t slot, uint32_t kStart) __aicore__ {
            const uint32_t kAct = (k_ - kStart < K_SB) ? (k_ - kStart) : K_SB;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(4 + slot);
            AscendC::Dn2NzParams p{};
            p.dnNum = 1U;
            p.nValue = kAct / 64U;
            p.dValue = columns;
            p.srcDValue = scFull / 2U;
            p.dstNzC0Stride = kAct / 64U;
            p.dstNzNStride = 1U;
            AscendC::DataCopy(l1SB_[slot].template ReinterpretCast<half>(),
                              gmSB[static_cast<uint64_t>(n) * scFull + (kStart / 32U)].template ReinterpretCast<half>(), p);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(4 + slot);
        };

        loadAB(abSlot_, 0U);
        loadSA(saSlot_, 0U);
        loadSB(sbSlot_, 0U);

        AscendC::LoadData2DParamsV2 pA{}, pB{};
        pA.mStep = static_cast<uint8_t>(alignedM / 16U);
        pA.srcStride = static_cast<uint16_t>(alignedM / 16U);
        pA.dstStride = static_cast<uint16_t>(alignedM / 16U);
        pB.mStep = static_cast<uint8_t>(columns / 16U);
        pB.srcStride = static_cast<uint16_t>(columns / 16U);
        pB.dstStride = static_cast<uint16_t>(columns / 16U);

        AscendC::LoadData2DMxParams mxA{}, mxB{};
        mxA.xStep = static_cast<uint8_t>(alignedM / 16U);
        mxB.xStep = static_cast<uint8_t>(columns / 16U);

        AscendC::MmadParams mp{};
        mp.m = static_cast<uint16_t>(rows);
        mp.n = static_cast<uint16_t>(columns);
        mp.disableGemv = true;

        const uint32_t kSteps = (k_ + K_STEP - 1U) / K_STEP;
        uint32_t saStart = 0U, sbStart = 0U;
        uint16_t yPosA = 0U, yPosB = 0U;

        for (uint32_t kIdx = 0U; kIdx < kSteps; ++kIdx) {
            const uint32_t kOff = kIdx * K_STEP;
            const uint32_t kAct = (k_ - kOff < K_STEP) ? (k_ - kOff) : K_STEP;

            if (kOff == sbStart) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(4 + sbSlot_);
                const uint32_t kActSB = (k_ - sbStart < K_SB) ? (k_ - sbStart) : K_SB;
                mxB.srcStride = static_cast<uint16_t>(kActSB / 64U);
                yPosB = 0U;
                if (sbStart + K_SB < k_) loadSB(sbSlot_ ^ 1U, sbStart + K_SB);
            }
            if (kOff == saStart) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2 + saSlot_);
                const uint32_t kActSA = (k_ - saStart < K_SA) ? (k_ - saStart) : K_SA;
                mxA.srcStride = static_cast<uint16_t>(kActSA / 64U);
                yPosA = 0U;
                if (saStart + K_SA < k_) loadSA(saSlot_ ^ 1U, saStart + K_SA);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(abSlot_);
            if (kOff + K_STEP < k_) loadAB(abSlot_ ^ 1U, kOff + K_STEP);

            const uint32_t subSteps = (kAct + L0_K - 1U) / L0_K;
            for (uint32_t sub = 0U; sub < subSteps; ++sub) {
                const uint32_t subK = (kAct - sub * L0_K < L0_K) ? (kAct - sub * L0_K) : L0_K;
                const uint8_t kStepC0 = static_cast<uint8_t>(subK / 32U);
                const uint8_t yStepMx = static_cast<uint8_t>(subK / 64U);
                pA.kStep = kStepC0;
                pB.kStep = kStepC0;
                pA.kStartPosition = static_cast<uint16_t>(sub * 4U);
                pB.kStartPosition = static_cast<uint16_t>(sub * 4U);
                mxA.yStep = yStepMx;
                mxA.dstStride = yStepMx;
                mxA.yStartPosition = yPosA;
                mxB.yStep = yStepMx;
                mxB.dstStride = yStepMx;
                mxB.yStartPosition = yPosB;
                mp.k = static_cast<uint16_t>(subK);

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Id_);
                AscendC::LoadData(l0A_[l0Id_], l1A_[abSlot_], l1SA_[saSlot_], pA, mxA);
                AscendC::LoadData(l0B_[l0Id_], l1B_[abSlot_], l1SB_[sbSlot_], pB, mxB);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Id_);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Id_);
                mp.cmatrixInitVal = (kIdx == 0U && sub == 0U);
                mp.unitFlag = (kIdx == kSteps - 1U && sub == subSteps - 1U) ? 0b11 : 0b10;
                AscendC::Mmad(l0C_, l0A_[l0Id_], l0B_[l0Id_], mp);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Id_);
                l0Id_ ^= 1U;
                yPosA += yStepMx;
                yPosB += yStepMx;
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(abSlot_);
            abSlot_ ^= 1U;
            const uint32_t nextK = kOff + kAct;
            if (nextK == k_ || nextK >= saStart + K_SA) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2 + saSlot_);
                saSlot_ ^= 1U;
                saStart += K_SA;
            }
            if (nextK == k_ || nextK >= sbStart + K_SB) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4 + sbSlot_);
                sbSlot_ ^= 1U;
                sbStart += K_SB;
            }
        }

        AscendC::GlobalTensor<C> gc;
        gc.SetGlobalBuffer(reinterpret_cast<__gm__ C*>(First ? addr_.gmm1OutGlobal : addr_.gmm2OutGlobal));
        auto cv = tla::MakeTensor(gc, tla::MakeLayout<C, Row>(m_, n_), Catlass::Arch::PositionGM{});
        auto tileC = tla::GetTile(cv, tla::MakeCoord(m, n), tla::MakeShape(rows, columns));
        auto tL0C = tla::MakeTensor(l0C_, tla::MakeLayoutL0C(rows, columns), Catlass::Arch::PositionL0C{});
        typename Copy::template CopyL0CToDst<decltype(tileC)> copyC;
        copyC(tileC, tL0C, 0b11);
    }

public:
    __aicore__ inline SharedMxGmm()
    {
        for (uint32_t i = 0U; i < 2U; ++i) {
            l1A_[i] = resource_.l1Buf.template GetBufferByByte<F>(i * 64U * 1024U);
            l1B_[i] = resource_.l1Buf.template GetBufferByByte<F>(128U * 1024U + i * 64U * 1024U);
            l1SA_[i] = resource_.l1Buf.template GetBufferByByte<S>(256U * 1024U + i * 16U * 1024U);
            l1SB_[i] = resource_.l1Buf.template GetBufferByByte<S>(288U * 1024U + i * 40U * 1024U);
            l0A_[i] = resource_.l0ABuf.template GetBufferByByte<AscendC::mx_fp8_e4m3_t>(i * 32U * 1024U);
            l0B_[i] = resource_.l0BBuf.template GetBufferByByte<AscendC::mx_fp8_e4m3_t>(i * 32U * 1024U);
        }
        l0C_ = resource_.l0CBuf.template GetBufferByByte<float>(0U);
    }
    __aicore__ inline ~SharedMxGmm()
    {
        Deactivate();
    }
    template <class Problem>
    __aicore__ inline void UpdateProblem(const Problem& p, const UrmaMegaMoeImpl::GMMAddrInfo& addr)
    {
        m_ = p.m;
        n_ = p.n;
        k_ = p.k;
        scaleK_ = p.scaleK;
        addr_ = addr;
    }
    __aicore__ inline void Begin()
    {
        Activate();
    }
    __aicore__ inline void Compute(uint32_t m, uint32_t n, uint32_t rows, uint32_t cols)
    {
        Projection(m, n, rows, cols);
        if constexpr (First) Projection(m, n + n_ / 2U, rows, cols);
    }
    __aicore__ inline void ComputeHalf(uint32_t m, uint32_t n, uint32_t rows, uint32_t cols)
    {
        Projection(m, n, rows, cols);
    }
    __aicore__ inline void End(bool = false)
    {
        Deactivate();
    }
};

// Shared-only A16W16 (BF16xBF16 -> BF16). Raw weights are contiguous ND [N,K],
// interpreted as column-major [K,N]. Pure AIC execution; no AIV0 involvement.
template <bool First>
class SharedBf16Gmm {
    using Arch = Catlass::Arch::Ascend950;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using T = bfloat16_t;
    using Copy = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, T, Row, T, Col, T, Row, void>;
    using Policy = Catlass::Gemm::MmadPingpong<Arch, true, false, 1, false, 2, 2, 2, 2>;
    using L1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
    using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<64>>;
    using Block = Catlass::Gemm::Block::MegaMoeBlockMmadBf16<Policy, L1, L0, T, T, T, Copy>;
    Catlass::Gemm::Block::MegaMoeResource resource_;
    Block block_;
    UrmaMegaMoeImpl::GMMAddrInfo addr_{};
    uint32_t m_ = 0, n_ = 0, k_ = 0;

    template <class Element, class Layout>
    __aicore__ inline auto View(GM_ADDR p, const Layout& layout)
    {
        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(p));
        return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
    }
    __aicore__ inline void Projection(uint32_t m, uint32_t n, uint32_t rows, uint32_t columns)
    {
        auto av = View<T>(addr_.aGlobal, tla::MakeLayout<T, Row>(m_, k_));
        auto bv = View<T>(addr_.bGlobal, tla::MakeLayout<T, Col>(k_, n_));
        auto cv = View<T>(First ? addr_.gmm1OutGlobal : addr_.gmm2OutGlobal, tla::MakeLayout<T, Row>(m_, n_));
        auto a = tla::GetTile(av, tla::MakeCoord(m, 0), tla::MakeShape(rows, k_));
        auto b = tla::GetTile(bv, tla::MakeCoord(0, n), tla::MakeShape(k_, columns));
        auto c = tla::GetTile(cv, tla::MakeCoord(m, n), tla::MakeShape(rows, columns));
        block_(a, b, c, Catlass::GemmCoord{rows, columns, k_});
    }

public:
    __aicore__ inline SharedBf16Gmm() : block_(resource_) {}
    template <class Problem>
    __aicore__ inline void UpdateProblem(const Problem& p, const UrmaMegaMoeImpl::GMMAddrInfo& addr)
    {
        m_ = p.m;
        n_ = p.n;
        k_ = p.k;
        addr_ = addr;
    }
    __aicore__ inline void Begin() {}
    __aicore__ inline void Compute(uint32_t m, uint32_t n, uint32_t rows, uint32_t cols)
    {
        Projection(m, n, rows, cols);
        if constexpr (First) Projection(m, n + n_ / 2U, rows, cols);
    }
    __aicore__ inline void ComputeHalf(uint32_t m, uint32_t n, uint32_t rows, uint32_t cols)
    {
        Projection(m, n, rows, cols);
    }
    __aicore__ inline void End(bool = false)
    {
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
    }
};
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
// Six independent input/output slots. Routed accumulation remains FP32 across
// the local join; shared GMM2 is BF16. Like main Unpermute, cast only after Add.
struct SharedAddUb {
    static constexpr uint32_t width = 2048U, slots = 6U;
    static constexpr uint32_t routed = 0U;
    static constexpr uint32_t shared = routed + slots * width * 4U;
    static constexpr uint32_t expanded = shared + slots * width * 2U;
    static constexpr uint32_t output = expanded + slots * width * 4U;
    static constexpr uint32_t end = output + slots * width * 2U;
};
static_assert(SharedAddUb::end == 144U * 1024U);

template <class S, class TraceSink>
__aicore__ inline void SharedAdd(const Arguments& a, uint32_t worker, TraceSink& timer)
{
    using namespace AscendC;
    using U = SharedAddUb;
    static_assert(U::end <= kRequiredUbBytes);
    GlobalTensor<float> routed;
    GlobalTensor<bfloat16_t> shared, output;
    routed.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.sharedRoutedOutput));
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.sharedOutput));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.output));
    LocalTensor<float> x(TPosition::VECCALC, U::routed, U::slots * U::width);
    LocalTensor<bfloat16_t> y(TPosition::VECCALC, U::shared, U::slots * U::width);
    LocalTensor<float> fy(TPosition::VECCALC, U::expanded, U::slots * U::width);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, U::output, U::slots * U::width);
    const auto start = timer.TraceBegin();
    const uint64_t total = uint64_t(a.config.bs) * S::kHidden;
    const uint64_t tiles = (total + U::width - 1U) / U::width;
    const uint64_t count = worker < tiles ? (tiles - 1U - worker) / S::kVectorCores + 1U : 0U;
    for (uint32_t slot = 0; slot < U::slots; ++slot) {
        SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
        SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
    uint64_t submitted = 0, consumed = 0;
    while (consumed < count) {
        // Prefill / replenish without waiting for MTE3 on the scalar pipe.
        while (submitted < count && submitted - consumed < U::slots) {
            const uint32_t slot = submitted % U::slots, base = slot * U::width;
            const auto event = static_cast<TEventID>(slot);
            const uint64_t offset = (worker + submitted * S::kVectorCores) * U::width;
            const uint32_t n = total - offset < U::width ? total - offset : U::width;
            WaitFlag<HardEvent::V_MTE2>(event);
            DataCopy(x[base], routed[offset], n);
            DataCopy(y[base], shared[offset], n);
            SetFlag<HardEvent::MTE2_V>(event);
            ++submitted;
        }
        const uint32_t slot = consumed % U::slots, base = slot * U::width;
        const auto event = static_cast<TEventID>(slot);
        const uint64_t offset = (worker + consumed * S::kVectorCores) * U::width;
        const uint32_t n = total - offset < U::width ? total - offset : U::width;
        WaitFlag<HardEvent::MTE2_V>(event);
        Cast(fy[base], y[base], RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Add(fy[base], x[base], fy[base], n);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(event);   // input slot may be refilled
        WaitFlag<HardEvent::MTE3_V>(event);  // protect previous output in this slot
        Cast(result[base], fy[base], RoundMode::CAST_RINT, n);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopy(output[offset], result[base], n);
        SetFlag<HardEvent::MTE3_V>(event);
        ++consumed;
    }
    for (uint32_t slot = 0; slot < U::slots; ++slot) {
        WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
        WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(slot));
    }
    PipeBarrier<PIPE_ALL>();  // one terminal drain, never a per-tile scalar wait
    timer.TraceEnd(TraceEvent::SharedAdd, start);
}
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
using SharedGmm1 = SharedMxGmm<true>;
using SharedGmm2 = SharedMxGmm<false>;
__aicore__ inline Arguments SharedView(const Arguments& a)
{
    Arguments v = a;
    v.config.intermediate = a.sharedIntermediate;
    v.config.isPerExpertWeightTensor = a.config.sharedWeightList;
    v.weight1 = a.sharedWeight1;
    v.weight2 = a.sharedWeight2;
    v.weightScale1 = a.sharedScale1;
    v.weightScale2 = a.sharedScale2;
    v.gmm1Output = a.sharedGmm1;
    v.activation = a.sharedActivation;
    v.activationScale = a.sharedActivationScale;
    v.gmm2Output = a.sharedOutput;
    v.gmm2Contiguous = a.sharedOutput;
    v.activationRingGroups = 0U;
    v.gmm2RingCvs = 0U;
    return v;
}
template <class S>
__aicore__ inline Fragment SharedFragmentM(const Arguments& a, uint32_t group, uint32_t stm)
{
    const uint32_t row = group * stm;
    const uint32_t rows = a.config.bs - row < stm ? a.config.bs - row : stm;
    return {0, 0, row, rows, 0, uint64_t(group) * (a.sharedIntermediate / 256U), uint64_t(group) * (S::kHidden / 256U)};
}
template <class S>
__aicore__ inline Fragment SharedFragment(const Arguments& a, uint32_t group)
{
    return SharedFragmentM<S>(a, group, 256U);
}
template <class T, bool First>
struct SharedOutputBackend {
    const Arguments& a;
    T& timer;
    uint32_t waitVectorCores = 0U;
    bool resetSeen = false;
    __aicore__ inline void Arm()
    {
        SetFlag<HardEvent::FIX_S>(EVENT_ID1);
    }
    __aicore__ inline void Complete(bool, uint64_t tile, const TraceMeta& m)
    {
        const auto start = timer.TraceBegin();
        WaitFlag<HardEvent::FIX_S>(EVENT_ID1);
        timer.TraceEnd(First ? TraceEvent::SharedGmm1Drain : TraceEvent::SharedGmm2Drain, start, m);
        if constexpr (First) {
            if (waitVectorCores != 0U && !resetSeen) {
                auto* f = reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 1U * kFlagBytes);
                while (ReadGmByPassDCache(f) < static_cast<int32_t>(waitVectorCores)) {
                    const uint64_t tick = GetSystemCycle();
                    while (GetSystemCycle() - tick < 64U) {
                    }
                }
                resetSeen = true;
            }
            UrmaAtomicAdd(ComputeFlag(a.sharedGmm1Done, tile), 1);
        } else {
            // Publish per-group SharedGmm2 completion into the head of sharedRoutedOutput
            // so Reduce can fuse SharedAdd per M256 group without a global barrier.
            UrmaAtomicAdd(ComputeFlag(a.sharedRoutedOutput, tile), 1);
        }
    }
};

// Pre-launch the first owned tile of A16W16 BF16 SharedGmm1 during RoutePrepare
// (before SyncAll #1) to overlap AIC compute with AIV input quant and routing.
// Does NOT touch sharedGmm1Done (which ResetInvocationFlags clears concurrently);
// RunSharedGmm<S, true> publishes sharedGmm1Done for this tile after SyncAll #2.
template <class S, class T>
__aicore__ inline bool RunSharedGmm1PreSync(const Arguments& a, uint32_t core, uint64_t& preSyncTile, T& timer)
{
    if constexpr (!S::kSharedBf16 || g_coreType != AIC) {
        (void)a;
        (void)core;
        (void)preSyncTile;
        (void)timer;
        return false;
    }
    if (a.config.inputIsBf16 == 0U) return false;
    auto v = SharedView(a);
    const uint32_t count = a.sharedIntermediate / 256U;
    for (uint32_t group = 0; group < (a.config.bs + 255U) / 256U; ++group) {
        const auto f = SharedFragment<S>(a, group);
        const uint32_t first = FirstOwnedComputeTile(uint64_t(group) * count,
                                                     RoutedOwnerResidue(true, core, S::kCubeCores), S::kCubeCores);
        if (first >= count) continue;
        SharedBf16Gmm<true> gmm;
        const UrmaMegaMoeImpl::BlockJobContext job{core, S::kCubeCores};
        auto config =
            UrmaGmmConfig::BuildGmm1ProblemConfig(FragmentShape<S>(v, f, a.sharedIntermediate), job, kComputeTileM);
        auto addr = Gmm1Addresses<S>(v, f, a.sharedIntermediate);
        addr.aGlobal = reinterpret_cast<GM_ADDR>(a.rawBf16X + f.rowBegin * S::kHidden * sizeof(bfloat16_t));
        addr.aScaleGlobal = nullptr;
        gmm.UpdateProblem(config, addr);
        gmm.Begin();
        TraceMeta meta = FragmentTraceMeta(f, group);
        meta.expert = S::kExperts;
        meta.tileN = first * 256U;
        meta.columns = 256U;
        const auto start = timer.TraceBegin();
        gmm.Compute(0, first * 256U, f.rows, 256U);
        timer.TraceEnd(TraceEvent::SharedGmm1Tile, start, meta);
        gmm.End(true);
        preSyncTile = f.gmm1TileBegin + first;
        return true;
    }
    return false;
}

template <class S, bool First, class T>
__aicore__ inline void RunSharedGmm(const Arguments& a, uint32_t core, T& timer, bool hasPreSync = false,
                                    uint64_t preSyncTile = 0U, bool waitAivReset = false)
{
    (void)hasPreSync;
    (void)preSyncTile;
    auto v = SharedView(a);
    using GmmType = std::conditional_t<S::kSharedBf16, SharedBf16Gmm<First>, SharedMxGmm<First, S::kSharedFp8Nz>>;
    GmmType gmm;
    SharedOutputBackend<T, First> backend{a, timer, waitAivReset ? S::kVectorCores : 0U, false};
    TileCompletion<SharedOutputBackend<T, First>> pending(backend);
    const uint32_t stm = SharedTileM(a.config.bs);
    const uint32_t sharedGroups = SharedGroupCount(a.config.bs);
    const uint32_t nPerHalf = a.sharedIntermediate / 256U;
    const uint32_t g1PerGroup = 2U * nPerHalf;
    const uint32_t g2PerGroup = S::kHidden / 256U;
    const uint32_t g1Total = sharedGroups * g1PerGroup;
    const uint32_t g2Total = sharedGroups * g2PerGroup;
    bool active = false;
    uint32_t prevGroup = UINT32_MAX;
    uint32_t waitedM256Group = UINT32_MAX;
    Fragment curFrag{};
    const UrmaMegaMoeImpl::BlockJobContext job{core, S::kCubeCores};

    if constexpr (First) {
        // Unpaired Gate/Up N=256 tasks across all CubeCores; adjacent cores own Gate
        // and Up of the same (group, nTile) so SharedActivation unlocks immediately.
        for (uint32_t task = core; task < g1Total; task += S::kCubeCores) {
            const uint32_t group = task / g1PerGroup;
            const uint32_t inGroup = task % g1PerGroup;
            const uint32_t nTile = inGroup >> 1U;
            const uint32_t half = inGroup & 1U;
            if (group != prevGroup) {
                curFrag = SharedFragmentM<S>(a, group, stm);
                auto config = UrmaGmmConfig::BuildGmm1ProblemConfig(
                    FragmentShape<S>(v, curFrag, a.sharedIntermediate), job, kComputeTileM);
                auto addr = Gmm1Addresses<S>(v, curFrag, a.sharedIntermediate);
                if constexpr (S::kSharedBf16) {
                    addr.aGlobal =
                        reinterpret_cast<GM_ADDR>(a.rawBf16X + curFrag.rowBegin * S::kHidden * sizeof(bfloat16_t));
                    addr.aScaleGlobal = nullptr;
                } else {
                    addr.aGlobal = reinterpret_cast<GM_ADDR>(a.x + curFrag.rowBegin * S::kHidden);
                    addr.aScaleGlobal = reinterpret_cast<GM_ADDR>(a.xScale + curFrag.rowBegin * (S::kHidden / 32U));
                }
                gmm.UpdateProblem(config, addr);
                gmm.Begin();
                active = true;
                prevGroup = group;
            }
            const uint32_t colOffset = (half * nPerHalf + nTile) * 256U;
            TraceMeta meta = FragmentTraceMeta(curFrag, group);
            meta.expert = S::kExperts;
            meta.tileN = colOffset;
            meta.columns = 256U;
            const auto start = timer.TraceBegin();
            if constexpr (g_coreType == AIC) gmm.ComputeHalf(0U, colOffset, curFrag.rows, 256U);
            timer.TraceEnd(TraceEvent::SharedGmm1Tile, start, meta);
            if constexpr (g_coreType == AIC) {
                pending.AfterSubmit(true, uint64_t(group) * nPerHalf + nTile, meta);
            }
        }
    } else {
        // Right-aligned wave LPT SharedGmm2: when SharedGmm1's per-core row work fits within
        // one M256 tile (maxG1TilesPerCore * stm <= kComputeTileM), SharedGmm1 finishes before
        // RouteSummaryReady so all CubeCores resync at WaitRouteSummary (r1=0 avoids G2 tail).
        // Otherwise cores 0..r1-1 enter routed compute later, so balance SharedGmm2 against g1Total.
        const uint32_t maxG1TilesPerCore = (g1Total + S::kCubeCores - 1U) / S::kCubeCores;
        const uint32_t g1ForBalance = (maxG1TilesPerCore * stm <= kComputeTileM) ? 0U : g1Total;
        const uint32_t myCount =
            SharedGmm2MyCount(core, S::kCubeCores, g1ForBalance, g2Total, S::kHidden, a.sharedIntermediate);
        for (uint32_t idx = 0U; idx < myCount; ++idx) {
            const uint32_t task =
                SharedGmm2WaveTask(core, idx, S::kCubeCores, g1ForBalance, g2Total, S::kHidden, a.sharedIntermediate);
            const uint32_t group = task / g2PerGroup;
            const uint32_t tile = task % g2PerGroup;
            const uint32_t m256Group = (stm == 128U) ? (group >> 1U) : group;
            if (group != prevGroup) {
                curFrag = SharedFragmentM<S>(a, group, stm);
                auto config = UrmaGmmConfig::BuildGmm2ProblemConfig(
                    FragmentShape<S>(v, curFrag, a.sharedIntermediate), job, kComputeTileM);
                auto addr = Gmm2Addresses<S>(v, curFrag, a.sharedIntermediate);
                if constexpr (S::kSharedBf16) {
                    addr.aGlobal = reinterpret_cast<GM_ADDR>(
                        a.sharedActivation + curFrag.rowBegin * a.sharedIntermediate * sizeof(bfloat16_t));
                    addr.aScaleGlobal = nullptr;
                }
                addr.gmm2OutGlobal = reinterpret_cast<GM_ADDR>(a.sharedOutput + curFrag.rowBegin * S::kHidden * 2U);
                if constexpr (g_coreType == AIC) {
                    if (m256Group != waitedM256Group) {
                        const uint32_t m256Row = m256Group * 256U;
                        const uint32_t m256Rows = a.config.bs - m256Row < 256U ? a.config.bs - m256Row : 256U;
                        const uint32_t expected = nPerHalf * ((m256Rows + 127U) / 128U);
                        const bool ready =
                            ReadGmByPassDCache(ComputeFlag(a.sharedActivationDone, m256Group)) >=
                            static_cast<int32_t>(expected);
                        pending.BeforeDependency(ready);
                        if (!ready) WaitComputeFlag(a.sharedActivationDone, m256Group, expected);
                        waitedM256Group = m256Group;
                    }
                }
                gmm.UpdateProblem(config, addr);
                gmm.Begin();
                active = true;
                prevGroup = group;
            }
            TraceMeta meta = FragmentTraceMeta(curFrag, group);
            meta.expert = S::kExperts;
            meta.tileN = tile * 256U;
            meta.columns = 256U;
            const auto start = timer.TraceBegin();
            if constexpr (g_coreType == AIC) gmm.Compute(0U, tile * 256U, curFrag.rows, 256U);
            timer.TraceEnd(TraceEvent::SharedGmm2Tile, start, meta);
            if constexpr (g_coreType == AIC) pending.AfterSubmit(false, m256Group, meta);
        }
    }
    if constexpr (g_coreType == AIC) pending.Flush();
    if (active) {
        const auto start = timer.TraceBegin();
        gmm.End(First && g_coreType == AIC);  // W8 has no paired AIV0 context to retire.
        timer.TraceEnd(First ? TraceEvent::SharedGmm1Drain : TraceEvent::SharedGmm2Drain, start);
    }
}

struct SharedWaitScope {
    Timer& timer;
    bool& waiting;
    uint64_t& start;
    const TraceMeta& meta;
    TraceEvent event;
    __aicore__ inline void Before()
    {
        if (waiting) {
            (void)start;
            waiting = false;
        }
    }
};
template <class S>
class SharedActivationState {
public:
    __aicore__ inline SharedActivationState(const Arguments& a, uint32_t worker, Timer& t,
                                            uint32_t workers = S::kCubeCores)
        : a_(a), worker_(worker), workers_(workers), timer_(t)
    {
        total_ = SharedTaskCount(a.config.bs, a.sharedIntermediate);
        owned_ = SharedOwnedTasks(total_, worker_, workers_);
    }
    __aicore__ inline void ResetWorkers(uint32_t worker, uint32_t workers)
    {
        worker_ = worker;
        workers_ = workers;
        owned_ = SharedOwnedTasks(total_, worker_, workers_);
        finished_ = 0U;
        cursor_ = 0U;
        for (uint32_t w = 0U; w < kSharedDoneWords; ++w) done_[w] = 0ULL;
    }
    __aicore__ inline bool Done() const
    {
        return finished_ == owned_;
    }
    template <class BeforeWork>
    __aicore__ inline bool TryOne(BeforeWork& before)
    {
        for (uint32_t j = 0; j < owned_; ++j) {
            const uint32_t local = (cursor_ + j) % owned_;
            if (done_[local / 64] & (uint64_t{1} << (local % 64))) continue;
            const uint32_t task = worker_ + local * workers_;
            const auto assignment = SharedTaskAt(task, a_.sharedIntermediate);
            const uint32_t group = assignment.group, tile = assignment.tile, slice = assignment.slice;
            const auto f = SharedFragment<S>(a_, group);
            if (slice * 128 >= f.rows) {
                Mark(local);
                continue;
            }
            const uint64_t gmm1FlagIdx =
                (SharedTileM(a_.config.bs) == 128U)
                    ? (uint64_t(group * 2U + slice) * (a_.sharedIntermediate / 256U) + tile)
                    : (f.gmm1TileBegin + tile);
            if (ReadGmByPassDCache(ComputeFlag(a_.sharedGmm1Done, gmm1FlagIdx)) < 2) continue;
            before.Before();  // End a prior idle bar before recording actual shared work.
            // Soft shared activation must never overwrite the low128KiB FIX
            // mailbox, even while no issue has yet been observed by Scalar.
            constexpr uint32_t highUb = 128U * 1024U;
            const uint32_t inter = a_.sharedIntermediate, n = tile * 256U;
            GlobalTensor<bfloat16_t> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_.sharedGmm1));
            const uint32_t m = slice * 128U, rows = f.rows - m < 128U ? f.rows - m : 128U;
            auto meta = ComputeTileTraceMeta(FragmentTraceMeta(f, group), m, n, rows, 256U);
            meta.expert = S::kExperts;
            const auto start = timer_.TraceBegin();
            if constexpr (S::kSharedBf16) {
                constexpr uint32_t kSubRows = 32U;
                constexpr uint32_t kElems = kSubRows * 256U;
                constexpr uint32_t kBf16Bytes = kElems * sizeof(bfloat16_t);
                constexpr uint32_t kFp32Bytes = kElems * sizeof(float);
                static_assert(highUb + 2U * kBf16Bytes + 2U * kFp32Bytes <= kAiv1PersistentUbBase);
                GlobalTensor<bfloat16_t> dstGm;
                dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_.sharedActivation));
                LocalTensor<bfloat16_t> gateBf16(TPosition::VECIN, highUb, kElems);
                LocalTensor<bfloat16_t> upBf16(TPosition::VECIN, highUb + kBf16Bytes, kElems);
                LocalTensor<float> gateFp32(TPosition::VECCALC, highUb + 2U * kBf16Bytes, kElems);
                LocalTensor<float> upFp32(TPosition::VECCALC, highUb + 2U * kBf16Bytes + kFp32Bytes, kElems);
                LocalTensor<float> tmpFp32(TPosition::VECCALC, highUb, kElems);
                LocalTensor<bfloat16_t> outBf16(TPosition::VECOUT, highUb, kElems);
                const float limit = a_.activationClamp;
                for (uint32_t sub = 0; sub < rows; sub += kSubRows) {
                    const uint32_t actual = rows - sub < kSubRows ? rows - sub : kSubRows;
                    const uint32_t count = actual * 256U;
                    const uint64_t input = (f.rowBegin + m + sub) * (2U * inter) + n;
                    const DataCopyExtParams inCopy{static_cast<uint16_t>(actual), 512U, (2U * inter - 256U) * 2U, 0U,
                                                   0U};
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    DataCopyPad(gateBf16, gm[input], inCopy, {false, 0U, 0U, 0U});
                    DataCopyPad(upBf16, gm[input + inter], inCopy, {false, 0U, 0U, 0U});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    SetCtrlSpr<60, 60>(0);
                    Cast(gateFp32, gateBf16, RoundMode::CAST_NONE, count);
                    Cast(upFp32, upBf16, RoundMode::CAST_NONE, count);
                    PipeBarrier<PIPE_V>();
                    Mins(gateFp32, gateFp32, limit, count);
                    Mins(upFp32, upFp32, limit, count);
                    PipeBarrier<PIPE_V>();
                    Maxs(upFp32, upFp32, -limit, count);
                    Muls(tmpFp32, gateFp32, -1.0f, count);
                    PipeBarrier<PIPE_V>();
                    Exp(tmpFp32, tmpFp32, count);
                    PipeBarrier<PIPE_V>();
                    Adds(tmpFp32, tmpFp32, 1.0f, count);
                    PipeBarrier<PIPE_V>();
                    Div(gateFp32, gateFp32, tmpFp32, count);
                    PipeBarrier<PIPE_V>();
                    Mul(gateFp32, gateFp32, upFp32, count);
                    PipeBarrier<PIPE_V>();
                    Cast(outBf16, gateFp32, RoundMode::CAST_RINT, count);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    const uint64_t output = (f.rowBegin + m + sub) * inter + n;
                    const DataCopyExtParams outCopy{static_cast<uint16_t>(actual), 512U, 0U, (inter - 256U) * 2U, 0U};
                    DataCopyPad(dstGm[output], outBf16, outCopy);
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                }
            } else {
                using HighUbActivation = UrmaMegaMoeImpl::BlockEpilogueActivationMxQuant<fp8_e4m3fn_t, bfloat16_t, 64U,
                                                                                         256U, false, false, true>;
                constexpr uint32_t planeBytes = 64U * 256U * 2U;
                static_assert(highUb + 2U * planeBytes <= kAiv1PersistentUbBase);
                HighUbActivation op;
                op.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(a_.sharedActivation),
                         .yScaleGmAddr = reinterpret_cast<GM_ADDR>(a_.sharedActivationScale),
                         .clampLimit = a_.activationClamp,
                         .ubOffsetBytes = highUb});
                op.UpdateGlobalAddr({static_cast<int64_t>(f.rowBegin * inter),
                                     static_cast<int64_t>(f.rowBegin * (inter / 32U)), 0, 0, 0, 0});
                op.UpdateNextProblem({f.rows, inter, 0, 0});
                LocalTensor<bfloat16_t> gate(TPosition::VECIN, highUb, 64U * 256U);
                LocalTensor<bfloat16_t> up(TPosition::VECIN, highUb + planeBytes, 64U * 256U);
                for (uint32_t sub = 0; sub < rows; sub += 64U) {
                    const uint32_t actual = rows - sub < 64U ? rows - sub : 64U;
                    const uint64_t input = (f.rowBegin + m + sub) * (2U * inter) + n;
                    const DataCopyExtParams copy{static_cast<uint16_t>(actual), 512U, (2U * inter - 256U) * 2U, 0U, 0U};
                    SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
                    DataCopyPad(gate, gm[input], copy, {false, 0U, 0U, 0U});
                    DataCopyPad(up, gm[input + inter], copy, {false, 0U, 0U, 0U});
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    SetCtrlSpr<60, 60>(0);
                    op({actual, 256U, 0, 0},
                       {int64_t(m + sub) * inter + n, int64_t(m + sub) * (inter / 32U) + n / 32U, 0, 0, 0, 0});
                }
            }
            // The original M128 task/ready-count contract is unchanged: both
            // sub-slices completed their activation/scale MTE3 stores above.
            AtomicAdd(ComputeFlag(a_.sharedActivationDone, group), 1);
            timer_.TraceEnd(TraceEvent::SharedActivation, start, meta);
            Mark(local);
            cursor_ = (local + 1) % owned_;
            return true;
        }
        return false;
    }

private:
    __aicore__ inline void Mark(uint32_t i)
    {
        done_[i / 64] |= uint64_t{1} << (i % 64);
        ++finished_;
    }
    const Arguments& a_;
    uint32_t worker_;
    uint32_t workers_;
    Timer& timer_;
    uint64_t done_[kSharedDoneWords]{};  // BS16384/I16384: at most293 tasks per AIV1
    uint32_t total_ = 0, owned_ = 0, finished_ = 0, cursor_ = 0;
};

template <class S>
struct SharedIncoming {
    const Arguments& a;
    uint32_t core;
    bool peer = false, self = false;
    DispatchReceiveObserver dispatch;
    __aicore__ inline void Poll()
    {
        dispatch.Poll();
        if (core < CommunicationWorkers<S>()) ObserveIncomingCompletion<S>(a, core, peer, self);
    }
};

template <class S>
__aicore__ inline void RunActivationShared(Arguments& args, uint32_t worker, Timer& timer)
{
    const uint32_t activationWorkers = ActivationWorkers<S>();
    const uint32_t communicationWorkers = CommunicationWorkers<S>();
    uint32_t nextPackRound = kPackStartupRounds;
    PackBatch<S> pack(args, timer);
    PrepareActivationRoutes<S>(args, worker, nextPackRound, pack, timer);
    timer.CoarseBegin(CoarsePhase::Activation);
    SharedActivationState<S> shared(args, worker + communicationWorkers, timer);
    UrmaActivation epilogue;
    // Match main MegaMoE's unclamped SwiGLU. The epilogue default is zero,
    // which clamps every up value to zero and makes the entire FFN zero.
    epilogue.Init({.yGmAddr = reinterpret_cast<GM_ADDR>(args.activation),
                   .yScaleGmAddr = reinterpret_cast<GM_ADDR>(args.activationScale),
                   .clampLimit = args.activationClamp});
    uint32_t nextGather = worker;
    uint32_t nextActivation = 0U;
    uint32_t activationTile = 0U;

    bool packFinished = false;
    bool activationPrepared = false;
    bool idle = false;
    uint64_t idleStart = 0U;
    TraceEvent idleEvent = TraceEvent::WaitGmm1;
    TraceMeta idleMeta;
    while (nextGather < args.config.fragmentCount || nextActivation < args.config.fragmentCount ||
           nextPackRound < args.config.packRoundCount || !shared.Done()) {
        bool progress = false;
        // Skip groups without this worker's activation tile, but never skip a
        // scale gather merely because its owner has no activation in that group.
        while (nextActivation < args.config.fragmentCount) {
            const auto fragment = LoadFragment<S>(args, nextActivation);
            const uint32_t tileCount = FragmentGmm1Tiles<S>(args, fragment);
            if (!activationPrepared) {
                activationTile = FirstOwnedComputeTile(fragment.gmm1TileBegin, worker, activationWorkers);
                activationPrepared = true;
            }
            if (activationTile >= tileCount) {
                ++nextActivation;
                activationPrepared = false;
                continue;
            }
            if (ReadGmByPassDCache(ComputeFlag(args.gmm1Done, fragment.gmm1TileBegin + activationTile)) != 0) {
                if (idle) {
                    (void)idleStart;
                    idle = false;
                }
                pack.Close();  // Activation reuses DMA event IDs.
                RunReadyActivationTile<S>(args, worker, fragment, nextActivation, activationTile, epilogue, timer);
                activationTile += activationWorkers;
                progress = true;
            }
            break;
        }
        if (!progress && nextGather < args.config.fragmentCount) {
            const auto fragment = LoadFragment<S>(args, nextGather);
            if (AreGroupInputsReady<S>(args, fragment)) {
                if (idle) {
                    (void)idleStart;
                    idle = false;
                }
                pack.Close();  // Scale gather reuses DMA event IDs.
                GatherInputScale<S>(args, fragment, nextGather, timer);
                nextGather += activationWorkers;
                progress = true;
            }
        }
        // Only fall back to Pack when neither activation nor a scale gather
        // ran. Consecutive Pack quotas retain events/cursor; close them only
        // before actual activation/gather work or when all Pack is complete.
        if (!progress && nextPackRound < args.config.packRoundCount) {
            if (idle) {
                (void)idleStart;
                idle = false;
            }
            PackOneRound<S>(args, nextPackRound, worker + communicationWorkers, S::kCubeCores, pack);
            ++nextPackRound;
            progress = true;
        }
        if (!packFinished && nextPackRound >= args.config.packRoundCount) {
            pack.Close();
            MarkPackWorkerComplete(args);
            packFinished = true;
        }
        if (!progress && !shared.Done()) {
            pack.Close();
            SharedWaitScope before{timer, idle, idleStart, idleMeta, idleEvent};
            progress = shared.TryOne(before);
            if (!progress && nextGather >= args.config.fragmentCount && nextActivation >= args.config.fragmentCount) {
                const auto start = GetSystemCycle();
                while (GetSystemCycle() - start < 64U) {
                }
            }
        }
        if (!progress && (nextGather < args.config.fragmentCount || nextActivation < args.config.fragmentCount)) {
            if (!idle) {
                idleStart = 0U;
                idle = true;
                const bool waitingActivation = nextActivation < args.config.fragmentCount;
                const uint32_t index = waitingActivation ? nextActivation : nextGather;
                idleEvent = waitingActivation ? TraceEvent::WaitGmm1 : TraceEvent::WaitDispatch;
                idleMeta = FragmentTraceMeta(LoadFragment<S>(args, index), index);
            }
            const uint64_t backoff = GetSystemCycle();
            while (GetSystemCycle() - backoff < 64U) {
            }
        }
    }
    if (idle) (void)idleStart;
    pack.Close();
    // Empty compute workloads and <=2 Pack rounds can skip the loop entirely.
    if (!packFinished) MarkPackWorkerComplete(args);
    timer.CoarseEnd(CoarsePhase::Activation);
}

}  // namespace MegaMoeUrma
