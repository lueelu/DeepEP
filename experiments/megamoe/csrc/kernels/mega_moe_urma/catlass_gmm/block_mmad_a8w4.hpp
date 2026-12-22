// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026
#ifndef MEGA_MOE_CATLASS_BLOCK_MMAD_A8W4_HPP
#define MEGA_MOE_CATLASS_BLOCK_MMAD_A8W4_HPP

#include "kernels/mega_moe_common/catlass_gmm/resource.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/a8w4_k_plan.hpp"
#include "kernels/mega_moe_urma/catlass_gmm/segmented_row_io.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/numeric_size.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Block {

#if (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

// Based on CATLASS example 74. Only AIV0 produces the complete L1 B tile.
template <class DispatchPolicy_, class L1TileShape_, class L0TileShape_, class ElementA_, class ElementB_,
          class ElementC_, class ElementBias_, class TileCopy_,
          class TileMmad_ =
              Gemm::Tile::TileMmadTla<typename DispatchPolicy_::ArchTag, ElementA_, typename TileCopy_::LayoutTagL1A>>
struct MegaMoeBlockMmadA8W4 {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using TileCopy = TileCopy_;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = ElementA_;
    using LayoutA = typename TileCopy::LayoutA;
    using ElementB = ElementB_;
    using LayoutB = typename TileCopy::LayoutB;
    using ElementMxScaleA = typename TileCopy::ElementMxScaleA;
    using ElementMxScaleB = typename TileCopy::ElementMxScaleB;
    using ElementC = ElementC_;
    using LayoutC = typename TileCopy::LayoutC;
    using ElementBias = ElementBias_;
    using ElementL0A = typename helper::GetL0Element<ElementA, true>::Element;
    using ElementL0B = typename helper::GetL0Element<ElementB, true>::Element;

    using TileMmad = TileMmad_;

    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using CopyL1ToBT = typename TileCopy::CopyL1ToBT;

    using ElementAccumulator = typename TileCopy::ElementAccumulator;

    static constexpr bool HAS_BIAS = TileCopy::HAS_BIAS;

    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL1MxScaleA = typename TileCopy::LayoutTagL1MxScaleA;
    using LayoutTagL1MxScaleB = typename TileCopy::LayoutTagL1MxScaleB;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;

    static_assert(tla::is_tuple<L1TileShape>::value && tla::is_static<L1TileShape>::value,
                  "L1TileShape must be tla::tuple and static!");
    static_assert(tla::is_tuple<L0TileShape>::value && tla::is_static<L0TileShape>::value,
                  "L0TileShape must be tla::tuple and static!");

    static constexpr bool ENABLE_UNIT_FLAG = DispatchPolicy::ENABLE_UNIT_FLAG;
    static constexpr uint32_t STAGES = DispatchPolicy::STAGES;
    static constexpr bool ENABLE_L1_RESIDENT = DispatchPolicy::ENABLE_L1_RESIDENT;
    using Buffers = UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources;
    static constexpr uint32_t SCALE_STAGES = Buffers::ScaleStages;
    static constexpr uint32_t L1A_STAGES = DispatchPolicy::L1A_STAGES;
    static constexpr uint32_t L1B_STAGES = DispatchPolicy::L1B_STAGES;
    static constexpr uint32_t L0A_STAGES = DispatchPolicy::L0A_STAGES;
    static constexpr uint32_t L0B_STAGES = DispatchPolicy::L0B_STAGES;
    static constexpr uint32_t L0C_STAGES = DispatchPolicy::L0C_STAGES;

    static constexpr uint32_t L1_SCALE_FACTOR_K = DispatchPolicy::L1_SCALE_FACTOR_K;

    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});
    static constexpr uint32_t L0_TILE_M = tla::get<0>(L0TileShape{});
    static constexpr uint32_t L0_TILE_N = tla::get<1>(L0TileShape{});
    static constexpr uint32_t L0_TILE_K = tla::get<2>(L0TileShape{});

    // L1 tile size
    // A shrinks to two64KiB slots to give four64KiB slots to B.
    static constexpr uint32_t L1A_TILE_SIZE = Buffers::ABytes;
    static constexpr uint32_t L1B_TILE_SIZE = L1_TILE_N * L1_TILE_K * SizeOfBits<ElementB>::value / 8;
    static constexpr uint32_t L1SCALEA_TILE_SIZE =
        L1_TILE_M * L1_TILE_K / MX_SCALE_GROUP_NUM * sizeof(ElementMxScaleA) * L1_SCALE_FACTOR_K;
    static constexpr uint32_t L1SCALEB_TILE_SIZE =
        L1_TILE_N * L1_TILE_K / MX_SCALE_GROUP_NUM * sizeof(ElementMxScaleB) * L1_SCALE_FACTOR_K;
    static constexpr uint32_t L1_USED_SIZE = L1A_TILE_SIZE * L1A_STAGES + L1B_TILE_SIZE * L1B_STAGES +
                                             L1SCALEA_TILE_SIZE * SCALE_STAGES + L1SCALEB_TILE_SIZE * SCALE_STAGES;
    // L0 tile size
    static constexpr uint32_t L0A_TILE_SIZE = L0_TILE_M * L0_TILE_K * SizeOfBits<ElementL0A>::value / 8;
    static constexpr uint32_t L0B_TILE_SIZE = L0_TILE_K * L0_TILE_N * SizeOfBits<ElementL0B>::value / 8;
    static constexpr uint32_t L0C_TILE_SIZE = L1_TILE_M * L1_TILE_N * sizeof(ElementAccumulator);

    static_assert(L1_TILE_M == 256 && L1_TILE_N == 256 && L1_TILE_K == 256 && L1A_STAGES == 2 &&
                      L1B_STAGES == Buffers::BStages && L1_SCALE_FACTOR_K == 16 && SizeOfBits<ElementA>::value == 8 &&
                      SizeOfBits<ElementB>::value == 8 && !HAS_BIAS,
                  "B-deep A8W4 requires A2/B4/scale2 and no bias");

    // Check L0C_STAGES
    static_assert(!(ENABLE_UNIT_FLAG && L0C_STAGES != 1), "L0C_STAGES must be 1 when UnitFlag is true!");

    // Check LayoutC
    static_assert(tla::detail::isRowMajor<LayoutC>::value ||
                      ((std::is_same_v<ElementC, half> || std::is_same_v<ElementC, bfloat16_t> ||
                        std::is_same_v<ElementC, float>) &&
                       tla::detail::iszN<ElementC, LayoutC>::value),
                  "LayoutC only supports zN in half or bfloat16 or float, RowMajor in all dtype yet!");

    // Check L1TileShape::K and L0TileShape::K
    static_assert(L1_TILE_K % MX_BASEK_FACTOR == 0 && L0_TILE_K % MX_BASEK_FACTOR == 0,
                  "L1TileShape::K and L0TileShape::K must be multiples of 64!");

    // Check L1TileShape
    static_assert(L1_USED_SIZE <= ArchTag::L1_SIZE, "L1TileShape exceeding the L1 space!");

    // Check L0TileShape
    static_assert(L0A_TILE_SIZE * L0A_STAGES <= ArchTag::L0A_SIZE, "L0TileShape exceeding the L0A space!");
    static_assert(L0B_TILE_SIZE * L0B_STAGES <= ArchTag::L0B_SIZE, "L0TileShape exceeding the L0B space!");
    static_assert(L0C_TILE_SIZE * L0C_STAGES <= ArchTag::L0C_SIZE, "L0TileShape exceeding the L0C space!");

    static_assert(L1_TILE_M == L0_TILE_M && L1_TILE_N == L0_TILE_N,
                  "The situation where the basic blocks of L1 and L0 differ on the m and n axes is not supported yet");
    static_assert(L0_TILE_K <= L1_TILE_K, "L0TileShape::K cannot exceed L1TileShape::K");

    static_assert((!HAS_BIAS && (L1A_STAGES + L1B_STAGES) <= 8) || (HAS_BIAS && (L1A_STAGES + L1B_STAGES) <= 7),
                  "L1 Buffer overflow: Exceeds the supported range of EVENT(0~7)");

    static_assert((!HAS_BIAS && (L0A_STAGES + L0B_STAGES) <= 8) || (HAS_BIAS && (L0A_STAGES + L0B_STAGES) <= 7),
                  "L0 Buffer overflow: Exceeds the supported range of EVENT_ID(0~7)");

    static constexpr auto L1A_LAYOUT =
        tla::MakeLayout<ElementA, LayoutTagL1A>(tla::Int<L1_TILE_M>{}, tla::Int<L1_TILE_K>{});
    static constexpr auto L1B_LAYOUT =
        tla::MakeLayout<ElementB, LayoutTagL1B>(tla::Int<L1_TILE_K>{}, tla::Int<L1_TILE_N>{});
    static constexpr auto L1SCALEA_LAYOUT = tla::MakeMxScaleLayout<ElementMxScaleA, LayoutTagL1MxScaleA, false>(
        tla::Int<L1_TILE_M>{}, tla::Int<L1_TILE_K / MX_SCALE_GROUP_NUM * L1_SCALE_FACTOR_K>{});
    static constexpr auto L1SCALEB_LAYOUT = tla::MakeMxScaleLayout<ElementMxScaleB, LayoutTagL1MxScaleB, true>(
        tla::Int<L1_TILE_K / MX_SCALE_GROUP_NUM * L1_SCALE_FACTOR_K>{}, tla::Int<L1_TILE_N>{});
    static constexpr auto L1BIAS_LAYOUT = tla::MakeLayout(tla::Int<L1_TILE_N>{});
    static constexpr auto L0BIAS_LAYOUT = tla::MakeLayout(tla::Int<L0_TILE_N>{});

    // When enabling L1 resident mode, restore the pointer and coordinates that record the last state
    // to the initial state. if tow blockmmad instances need to be consecutively invoked at the kernel layer,
    // RestoreStatus() must be inserted between them.
    CATLASS_DEVICE
    void RestoreStatus()
    {
        l1MxScaleAListId = 0;
        l1MxScaleBListId = 0;
    }

    /// Construct
    CATLASS_DEVICE
    MegaMoeBlockMmadA8W4(MegaMoeResource& resource, uint32_t l1BufAddrStart = 0, bool activate = true)
    {
        static_assert(Buffers::ABase == 0U && L1A_TILE_SIZE == 64U * 1024U && Buffers::ScaleABase == 128U * 1024U);
        // Legacy L1 map: A[0,128), SA[128,192), SB[192,256), B[256,512) KiB.
        // Fast small-M L1 map (alignedM <= 128, N == 256/512):
        //   alignedM <= 64  : A[0,160) (l1ATensorList[0] & fastL1A64_1_), SA[160,176), SB[176,256), B[256,512)
        //   64<alignedM<=128: A[0,128) (l1ATensorList[0..1]), SA[128,152) (l1MxScaleATensorList[0]), SB[176,256), B[256,512)
        fastL1A64_1_ = resource.l1Buf.template GetBufferByByte<ElementA>(l1BufAddrStart + 80U * 1024U);
        fastL1SA64_ = resource.l1Buf.template GetBufferByByte<ElementMxScaleA>(l1BufAddrStart + 160U * 1024U);
        fastL1SB_[0] = resource.l1Buf.template GetBufferByByte<ElementMxScaleB>(l1BufAddrStart + 176U * 1024U);
        fastL1SB_[1] = resource.l1Buf.template GetBufferByByte<ElementMxScaleB>(l1BufAddrStart + 216U * 1024U);
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            l1BTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementB>(l1BufAddrStart + Buffers::BBase +
                                                                                 i * Buffers::BBytes);
        }
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            l1ATensorList[i] =
                resource.l1Buf.template GetBufferByByte<ElementA>(l1BufAddrStart + Buffers::ABase + i * L1A_TILE_SIZE);
        }
        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            l0ATensorList[i] = resource.l0ABuf.template GetBufferByByte<ElementL0A>(L0A_TILE_SIZE * i);
        }
        for (uint32_t i = 0; i < L0B_STAGES; i++) {
            l0BTensorList[i] = resource.l0BBuf.template GetBufferByByte<ElementL0B>(L0B_TILE_SIZE * i);
        }
        if constexpr (!ENABLE_UNIT_FLAG) {
            for (uint32_t i = 0; i < L0C_STAGES; i++) {
                l0CTensorList[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_TILE_SIZE * i);
            }
        } else {
            l0CTensorList[0] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(0U);
        }
        for (uint32_t i = 0; i < SCALE_STAGES; i++) {
            l1MxScaleATensorList[i] = resource.l1Buf.template GetBufferByByte<ElementMxScaleA>(
                l1BufAddrStart + Buffers::ScaleABase + i * Buffers::ScaleBytes);
            l1MxScaleBTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementMxScaleB>(
                l1BufAddrStart + Buffers::ScaleBBase + i * Buffers::ScaleBytes);
        }

        if (activate) {
            Activate();
        }
    }

    // Buffer views/event IDs are initialized once; stages sharing this hardware
    // still acquire/release the event tokens at each problem boundary.
    CATLASS_DEVICE
    void Activate(bool layoutAlreadySet = false)
    {
        if (active_) {
            return;
        }
        l1AListId = l1BListId = l0AListId = l0BListId = l0CListId = 0;
        fastAListId_ = fastSbListId_ = 0U;
        fastSaHold_ = fastResAHold_ = false;
        fastSbPrefetched_ = fastAPrefetched_ = false;
        fastLayoutInit_ = fastLastSmall64_ = false;
        lastPathFast_ = false;
        cachedATag_ = UINT64_MAX;
        cachedAM_ = cachedAK_ = 0U;
        RestoreStatus();
        if constexpr (ENABLE_UNIT_FLAG && tla::detail::isRowMajor<LayoutC>::value) {
            if (!layoutAlreadySet) {
                AscendC::SetMMLayoutTransform(true);
            }
        }
        for (uint32_t i = 0; i < L1A_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(i));
        }
        for (uint32_t i = 0; i < L1B_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1BEv(i));
        }
        for (uint32_t i = 0; i < L0A_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0AEv(i));
        }
        if constexpr (!ENABLE_UNIT_FLAG) {
            for (uint32_t i = 0; i < L0C_STAGES; ++i) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0CEv(i));
            }
        }
        active_ = true;
    }

    CATLASS_DEVICE
    void Deactivate(bool keepLayoutTransform = false)
    {
        if (!active_) {
            return;
        }
        ReleaseFastCache();
        if constexpr (ENABLE_UNIT_FLAG && tla::detail::isRowMajor<LayoutC>::value) {
            if (!keepLayoutTransform) {
                AscendC::SetMMLayoutTransform(false);
            }
        }
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(i));
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1BEv(i));
        }
        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0AEv(i));
        }
        if constexpr (!ENABLE_UNIT_FLAG) {
            for (uint32_t i = 0; i < L0C_STAGES; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0CEv(i));
            }
        }
        active_ = false;
    }

    CATLASS_DEVICE
    void PauseForLowL1()
    {
        if (!active_) return;
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(EVENT_ID0);
        ReleaseFastCache();
        if constexpr (ENABLE_UNIT_FLAG && tla::detail::isRowMajor<LayoutC>::value) {
            AscendC::SetMMLayoutTransform(false);
        }
        for (uint32_t i = 0; i < L1A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(i));
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1BEv(i));
        }
        for (uint32_t i = 0; i < L0A_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0AEv(i));
        }
        if constexpr (!ENABLE_UNIT_FLAG) {
            for (uint32_t i = 0; i < L0C_STAGES; i++) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0CEv(i));
            }
        }
    }

    CATLASS_DEVICE
    void ResumeFromLowL1()
    {
        if (!active_) return;
        // Preserve l1BListId and CrossCore BFull/BEmpty; reset only AIC-private low-L1/L0 state.
        l1AListId = l0AListId = l0BListId = l0CListId = 0;
        fastAListId_ = fastSbListId_ = 0U;
        fastSaHold_ = fastResAHold_ = false;
        fastSbPrefetched_ = fastAPrefetched_ = false;
        fastLayoutInit_ = fastLastSmall64_ = false;
        lastPathFast_ = false;
        cachedATag_ = UINT64_MAX;
        cachedAM_ = cachedAK_ = 0U;
        RestoreStatus();
        if constexpr (ENABLE_UNIT_FLAG && tla::detail::isRowMajor<LayoutC>::value) {
            AscendC::SetMMLayoutTransform(true);
        }
        for (uint32_t i = 0; i < L1A_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(i));
        }
        for (uint32_t i = 0; i < L1B_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1BEv(i));
        }
        for (uint32_t i = 0; i < L0A_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0AEv(i));
        }
        if constexpr (!ENABLE_UNIT_FLAG) {
            for (uint32_t i = 0; i < L0C_STAGES; ++i) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0CEv(i));
            }
        }
    }

    CATLASS_DEVICE
    ~MegaMoeBlockMmadA8W4()
    {
        Deactivate();
    }

    CATLASS_DEVICE static inline bool CanUseFastSmallM(uint32_t mBlockActual, uint32_t nBlockActual,
                                                       uint32_t kBlockActual, bool dualAiv, bool allowDynamicB = true)
    {
        if (dualAiv || mBlockActual == 0U || kBlockActual == 0U) return false;
        const uint32_t alignedM = RoundUp<16U>(mBlockActual);
        if (alignedM == 0U || alignedM > 128U) return false;
        const auto kPlan = UrmaMegaMoeImpl::GmmKernel::MakeA8W4KPlan(mBlockActual, nBlockActual, allowDynamicB);
        const uint32_t kb = kPlan.kb;
        const bool fastN256 =
            (nBlockActual == 256U && kBlockActual <= 5120U && (kBlockActual % 256U == 0U) && kb == 256U);
        const bool fastN512 =
            (nBlockActual == 512U && kBlockActual <= 2560U && (kBlockActual % 128U == 0U) && kb == 128U);
        return fastN256 || fastN512;
    }

    // Zero-TLA direct small-M fast path (alignedM <= 128, N=256/512): eliminates all per-tile
    // TLA layout/tensor/GetTile wrapper construction and uses direct Nd2Nz / Dn2Nz DMAs.
    template <class RowIO>
    CATLASS_DEVICE void ComputeFastSmallM(GM_ADDR aAddr, GM_ADDR saAddr, GM_ADDR sbAddr, GM_ADDR cAddr, uint32_t mTotal,
                                          uint32_t nTotal, uint32_t kBlockActual, uint32_t rowBegin, uint32_t weightN,
                                          uint32_t outputN, uint32_t mBlockActual, uint32_t nBlockActual,
                                          RowIO const& rowIO, uint64_t aCacheTag = UINT64_MAX,
                                          uint32_t nextWeightN = UINT32_MAX)
    {
        const uint32_t alignedM = RoundUp<16U>(mBlockActual);
        const bool fastN512 = (nBlockActual == 512U);
        const uint32_t kb = fastN512 ? 128U : 256U;
        const bool isSmall64 = (alignedM <= 64U);
        if (!lastPathFast_ || (fastLayoutInit_ && isSmall64 != fastLastSmall64_)) {
            ReleaseFastCache();
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7);
        }
        lastPathFast_ = true;
        fastLastSmall64_ = isSmall64;
        fastLayoutInit_ = true;

        const uint32_t l1ATotalBytes = isSmall64 ? (160U * 1024U) : (128U * 1024U);
        const uint32_t l1AHalfBytes = l1ATotalBytes >> 1U;
        const uint32_t fastKa = ((l1AHalfBytes / alignedM) / kb) * kb;
        const bool curResA = (alignedM * kBlockActual <= l1ATotalBytes);
        auto& l1ABuf0 = l1ATensorList[0];
        auto& l1ABuf1 = isSmall64 ? fastL1A64_1_ : l1ATensorList[1];
        auto& l1SABuf = isSmall64 ? fastL1SA64_ : l1MxScaleATensorList[0];

        constexpr int32_t evA0 = L1AEv(0);
        constexpr int32_t evA1 = L1AEv(1);
        constexpr int32_t evSA = L1BEv(0);
        const int32_t evSB = L1BEv(1U + fastSbListId_);

        const uint32_t scFull = kBlockActual / MX_SCALE_GROUP_NUM;
        const uint32_t scHalf = scFull >> 1U;
        const bool tagValid = (aCacheTag != UINT64_MAX);
        const bool sameTag = tagValid && fastSaHold_ && (aCacheTag == cachedATag_) &&
                             (mBlockActual == cachedAM_) && (kBlockActual == cachedAK_);
        const bool hasNextSameFrag = (nextWeightN != UINT32_MAX);

        AscendC::GlobalTensor<ElementMxScaleA> gmSA;
        AscendC::GlobalTensor<ElementMxScaleB> gmSB;
        gmSA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementMxScaleA*>(saAddr));
        gmSB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementMxScaleB*>(sbAddr));

        auto loadFastA = [&](AscendC::LocalTensor<ElementA>& dst, uint32_t kStart, uint32_t kAct) __aicore__ {
            if constexpr (RowIO::kGatherInput) {
                auto dstU8 = dst.template ReinterpretCast<uint8_t>();
                rowIO.GatherDirect(dstU8, alignedM, rowBegin, mBlockActual, kStart, kAct);
            } else {
                AscendC::GlobalTensor<ElementA> gmA;
                gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(aAddr));
                AscendC::Nd2NzParams pA{};
                pA.ndNum = 1U;
                pA.nValue = mBlockActual;
                pA.dValue = kAct;
                pA.srcDValue = kBlockActual;
                pA.dstNzC0Stride = alignedM;
                pA.dstNzNStride = 1U;
                AscendC::DataCopy(dst, gmA[static_cast<uint64_t>(rowBegin) * kBlockActual + kStart], pA);
            }
        };
        auto loadFastSB = [&](AscendC::LocalTensor<ElementMxScaleB>& dst, uint32_t colStart) __aicore__ {
            AscendC::Dn2NzParams p{};
            p.dnNum = 1U;
            p.nValue = scHalf;
            p.dValue = nBlockActual;
            p.srcDValue = scHalf;
            p.dstNzC0Stride = scHalf;
            p.dstNzNStride = 1U;
            AscendC::DataCopy(dst.template ReinterpretCast<half>(),
                              gmSB[static_cast<uint64_t>(colStart) * scFull].template ReinterpretCast<half>(), p);
        };

        bool needWaitSA = false;
        bool needWaitResA = false;
        if (!sameTag) {
            ReleaseFastCache();
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evSA);
            AscendC::Dn2NzParams pSA{};
            pSA.dnNum = 1U;
            pSA.nValue = scHalf;
            pSA.dValue = mBlockActual;
            pSA.srcDValue = scHalf;
            pSA.dstNzC0Stride = scHalf;
            pSA.dstNzNStride = 1U;
            AscendC::DataCopy(l1SABuf.template ReinterpretCast<half>(),
                              gmSA[static_cast<uint64_t>(rowBegin) * scFull].template ReinterpretCast<half>(), pSA);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evSA);
            fastSaHold_ = true;
            needWaitSA = true;

            if (curResA) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA1);
                loadFastA(l1ABuf0, 0U, kBlockActual);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evA0);
                fastResAHold_ = true;
                needWaitResA = true;
            }
            cachedATag_ = aCacheTag;
            cachedAM_ = mBlockActual;
            cachedAK_ = kBlockActual;
        }

        if (!fastSbPrefetched_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evSB);
            loadFastSB(fastL1SB_[fastSbListId_], weightN);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evSB);
        } else {
            fastSbPrefetched_ = false;
        }

        uint32_t aSlot = fastAListId_;
        if (!curResA) {
            if (!fastAPrefetched_) {
                const uint32_t firstKA = Min(fastKa, kBlockActual);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(aSlot ? evA1 : evA0);
                loadFastA(aSlot ? l1ABuf1 : l1ABuf0, 0U, firstKA);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(aSlot ? evA1 : evA0);
            } else {
                fastAPrefetched_ = false;
            }
        }

        if (needWaitSA) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evSA);
        }
        if (needWaitResA) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA0);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evSB);

        const uint8_t nFracs = static_cast<uint8_t>(nBlockActual / 16U);
        const uint8_t kStepC0 = fastN512 ? 2U : 4U;
        const uint8_t yStepMx = fastN512 ? 1U : 2U;
        const uint16_t l0K = fastN512 ? 64U : 128U;

        AscendC::LoadData2DParamsV2 pA{}, pB{};
        pA.mStep = static_cast<uint8_t>(alignedM / 16U);
        pA.kStep = kStepC0;
        pA.srcStride = static_cast<uint16_t>(alignedM / 16U);
        pA.dstStride = static_cast<uint16_t>(alignedM / 16U);
        pB.mStep = nFracs;
        pB.kStep = kStepC0;
        pB.srcStride = nFracs;
        pB.dstStride = nFracs;

        AscendC::LoadData2DMxParams mxA{}, mxB{};
        mxA.xStep = static_cast<uint8_t>(alignedM / 16U);
        mxA.yStep = yStepMx;
        mxA.dstStride = yStepMx;
        mxA.srcStride = static_cast<uint16_t>(scHalf);
        mxB.xStep = nFracs;
        mxB.yStep = yStepMx;
        mxB.dstStride = yStepMx;
        mxB.srcStride = static_cast<uint16_t>(scHalf);

        AscendC::MmadParams mp{};
        mp.m = static_cast<uint16_t>(mBlockActual);
        mp.n = static_cast<uint16_t>(nBlockActual);
        mp.k = l0K;
        mp.disableGemv = true;

        const uint32_t kSteps = kBlockActual / kb;
        const uint32_t sbPrefetchKIdx = (kSteps >= 3U) ? 1U : 0U;
        uint32_t aStart = 0U;
        uint16_t kPosA = 0U, yPos = 0U;
        auto& sbSlotBuf = fastL1SB_[fastSbListId_];

        for (uint32_t kIdx = 0U; kIdx < kSteps; ++kIdx) {
            const uint32_t kOff = kIdx * kb;
            if (!curResA && kOff == aStart) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(aSlot ? evA1 : evA0);
                kPosA = 0U;
                if (aStart + fastKa < kBlockActual) {
                    const uint32_t nextSlot = aSlot ^ 1U;
                    const uint32_t nextKA = Min(fastKa, kBlockActual - (aStart + fastKa));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextSlot ? evA1 : evA0);
                    loadFastA(nextSlot ? l1ABuf1 : l1ABuf0, aStart + fastKa, nextKA);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextSlot ? evA1 : evA0);
                } else if (hasNextSameFrag && tagValid) {
                    const uint32_t nextSlot = aSlot ^ 1U;
                    const uint32_t nextKA = Min(fastKa, kBlockActual);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextSlot ? evA1 : evA0);
                    loadFastA(nextSlot ? l1ABuf1 : l1ABuf0, 0U, nextKA);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextSlot ? evA1 : evA0);
                    fastAPrefetched_ = true;
                }
            }
            if (hasNextSameFrag && tagValid && kIdx == sbPrefetchKIdx) {
                const uint32_t nextSbSlot = fastSbListId_ ^ 1U;
                const int32_t evSBNext = L1BEv(1U + nextSbSlot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evSBNext);
                loadFastSB(fastL1SB_[nextSbSlot], nextWeightN);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evSBNext);
                fastSbPrefetched_ = true;
            }

            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIV_SYNC_AIC_FLAG + l1BListId);
            auto& curL1A = (curResA || aSlot == 0U) ? l1ABuf0 : l1ABuf1;
            auto& curL1B = l1BTensorList[l1BListId];

            for (uint32_t sub = 0U; sub < 2U; ++sub) {
                pA.kStartPosition = kPosA;
                pB.kStartPosition = static_cast<uint16_t>(sub * kStepC0);
                mxA.yStartPosition = yPos;
                mxB.yStartPosition = yPos;

                const int32_t l0Ev = L0AEv(l0AListId);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Ev);
                AscendC::LoadData(l0ATensorList[l0AListId], curL1A, l1SABuf, pA, mxA);
                AscendC::LoadData(l0BTensorList[l0BListId], curL1B, sbSlotBuf, pB, mxB);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Ev);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Ev);

                mp.cmatrixInitVal = (kIdx == 0U && sub == 0U);
                mp.unitFlag = (kIdx == kSteps - 1U && sub == 1U) ? 0b11 : 0b10;
                AscendC::Mmad(l0CTensorList[0], l0ATensorList[l0AListId], l0BTensorList[l0BListId], mp);

                l0BListId = (l0BListId + 1U < L0B_STAGES) ? (l0BListId + 1U) : 0U;
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Ev);
                l0AListId = (l0AListId + 1U < L0A_STAGES) ? (l0AListId + 1U) : 0U;

                kPosA += kStepC0;
                yPos += yStepMx;
            }

            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + l1BListId);
            l1BListId = (l1BListId + 1U == L1B_STAGES) ? 0U : (l1BListId + 1U);

            const uint32_t nextK = kOff + kb;
            if (!curResA && (nextK == kBlockActual || nextK >= aStart + fastKa)) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aSlot ? evA1 : evA0);
                aSlot ^= 1U;
                aStart += fastKa;
            }
        }

        fastAListId_ = aSlot;
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evSB);
        fastSbListId_ ^= 1U;
        if (!tagValid) {
            ReleaseFastCache();
        }

        auto layoutInL0C = tla::MakeLayoutL0C(mBlockActual, nBlockActual);
        auto tensorL0C = tla::MakeTensor(l0CTensorList[0], layoutInL0C, Arch::PositionL0C{});
        if constexpr (RowIO::kMayOutputToUb) {
            if (rowIO.storeToUb) {
                rowIO.StoreUb(tensorL0C, mBlockActual, nBlockActual);
                return;
            }
        }
        AscendC::GlobalTensor<ElementC> gc;
        gc.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(cAddr));
        auto cv = tla::MakeTensor(gc, tla::MakeLayout<ElementC, Catlass::layout::RowMajor>(mTotal, nTotal),
                                  Arch::PositionGM{});
        auto tileC = tla::GetTile(cv, tla::MakeCoord(rowBegin, outputN), tla::MakeShape(mBlockActual, nBlockActual));
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<decltype(tileC)>;
        CopyL0CToDst copyL0CToDst;
        copyL0CToDst.params.scale = 64;
        copyL0CToDst(tileC, tensorL0C, 0b11);
    }

    /// Perform a block-scoped matrix multiply-accumulate
    template <class TensorA, class TensorC, class TensorMxScaleA = EmptyClass, class TensorMxScaleB = EmptyClass,
              class TensorBias = EmptyClass, class RowIO = UrmaMegaMoeImpl::GmmKernel::ContiguousRowIO>
    CATLASS_DEVICE void operator()(TensorA& tensorA, TensorC& tensorC, GemmCoord const& actualShape,
                                   TensorMxScaleA const& tensorMxScaleA = {}, TensorMxScaleB const& tensorMxScaleB = {},
                                   bool allowDynamicB = false, TensorBias const& tensorBias = {},
                                   RowIO const& rowIO = {}, uint32_t rowBegin = 0, uint32_t columnBegin = 0,
                                   bool dualAiv = false, uint64_t aCacheTag = UINT64_MAX, bool hasNextSameFrag = false,
                                   TensorMxScaleB const& nextTensorMxScaleB = {})
    {
        // Check L1TileShape
        if constexpr (HAS_BIAS) {
            static constexpr uint32_t BIAS_BUF_SIZE = L0_TILE_N * sizeof(ElementAccumulator);
            static constexpr uint32_t L1BIAS_SIZE = L1_TILE_N * sizeof(ElementBias);
            static_assert(BIAS_BUF_SIZE <= ArchTag::BIAS_SIZE,
                          "BIAS_BUF_SIZE exceeding the BT space! Reduce L0_TILE_N");
            static_assert(L1_USED_SIZE + L1BIAS_SIZE <= ArchTag::L1_SIZE, "L1TileShape exceeding the L1 space!");
        }

        // datacopy tile
        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<TensorA>;
        using CopyGmToL1MxScaleA = typename TileCopy::template CopyGmToL1MxScaleA<TensorMxScaleA>;
        using CopyGmToL1MxScaleB = typename TileCopy::template CopyGmToL1MxScaleB<TensorMxScaleB>;
        using CopyL0CToDst = typename TileCopy::template CopyL0CToDst<TensorC>;
        CopyGmToL1A copyGmToL1A;
        CopyGmToL1MxScaleA copyGmToL1MxScaleA;
        CopyGmToL1MxScaleB copyGmToL1MxScaleB;
        CopyL0CToDst copyL0CToDst;

        uint32_t l1ScaleTileK = L1_TILE_K * L1_SCALE_FACTOR_K;

        uint32_t mBlockActual = actualShape.m();
        uint32_t kBlockActual = actualShape.k();
        uint32_t nBlockActual = actualShape.n();

        uint32_t mL1Actual = mBlockActual;
        if constexpr (std::is_same_v<ArchTag, Arch::AtlasA2>) {
            // Avoid using the gemv mode in mmad
            if (mL1Actual == 1) {
                mL1Actual = 16;
            }
        }
        uint32_t nL1Actual = nBlockActual;

        auto layoutInL0C = tla::MakeLayoutL0C(mL1Actual, nL1Actual);
        auto tensorL0C = tla::MakeTensor(l0CTensorList[l0CListId], layoutInL0C, Arch::PositionL0C{});

        const auto kPlan = UrmaMegaMoeImpl::GmmKernel::MakeA8W4KPlan(mBlockActual, nBlockActual, allowDynamicB);
        const uint32_t ka = kPlan.ka;
        const uint32_t kb = kPlan.kb;
        const uint32_t alignedM = RoundUp<16U>(mBlockActual);

        // Zero-TLA small-M fast path: supports both N=256 (kb=256, L0_K=128, K<=5120) and
        // wide N=512 (kb=128, L0_K=64, K<=2560) with resident L1A/L1SA and 2x40KiB DB Full-K L1SB.
        if constexpr (!HAS_BIAS && ENABLE_UNIT_FLAG && !RowIO::kScatterOutput) {
            const bool fastN256 =
                (nBlockActual == 256U && kBlockActual <= 5120U && (kBlockActual % 256U == 0U) && kb == 256U);
            const bool fastN512 =
                (nBlockActual == 512U && kBlockActual <= 2560U && (kBlockActual % 128U == 0U) && kb == 128U);
            if (!dualAiv && alignedM > 0U && alignedM <= 128U && kBlockActual > 0U && (fastN256 || fastN512)) {
                const bool isSmall64 = (alignedM <= 64U);
                if (!lastPathFast_ || (fastLayoutInit_ && isSmall64 != fastLastSmall64_)) {
                    ReleaseFastCache();
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7);
                }
                lastPathFast_ = true;
                fastLastSmall64_ = isSmall64;
                fastLayoutInit_ = true;

                const uint32_t l1ATotalBytes = isSmall64 ? (160U * 1024U) : (128U * 1024U);
                const uint32_t l1AHalfBytes = l1ATotalBytes >> 1U;
                const uint32_t fastKa = ((l1AHalfBytes / alignedM) / kb) * kb;
                const bool curResA = (alignedM * kBlockActual <= l1ATotalBytes);
                auto& l1ABuf0 = l1ATensorList[0];
                auto& l1ABuf1 = isSmall64 ? fastL1A64_1_ : l1ATensorList[1];
                auto& l1SABuf = isSmall64 ? fastL1SA64_ : l1MxScaleATensorList[0];

                constexpr int32_t evA0 = L1AEv(0);
                constexpr int32_t evA1 = L1AEv(1);
                constexpr int32_t evSA = L1BEv(0);
                const int32_t evSB = L1BEv(1U + fastSbListId_);

                const uint32_t scaleCount = kBlockActual / MX_SCALE_GROUP_NUM;
                const bool tagValid = (aCacheTag != UINT64_MAX);
                const bool sameTag = tagValid && fastSaHold_ && (aCacheTag == cachedATag_) &&
                                     (mBlockActual == cachedAM_) && (kBlockActual == cachedAK_);

                auto loadFastA = [&](AscendC::LocalTensor<ElementA>& dst, uint32_t kStart, uint32_t kAct) __aicore__ {
                    auto tL1A = tla::MakeTensor(dst, tla::MakeLayout<ElementA, LayoutTagL1A>(mL1Actual, kAct),
                                                Arch::PositionL1{});
                    if constexpr (RowIO::kGatherInput) {
                        rowIO.Gather(tL1A, rowBegin, mBlockActual, kStart, kAct);
                    } else {
                        auto tileA =
                            GetTile(tensorA, tla::MakeCoord(0, kStart), tla::MakeShape(mBlockActual, kAct));
                        copyGmToL1A(tL1A, tileA);
                    }
                };

                bool needWaitSA = false;
                bool needWaitResA = false;
                if (!sameTag) {
                    ReleaseFastCache();
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evSA);
                    auto scaleLayoutA =
                        tla::MakeMxScaleLayout<ElementMxScaleA, LayoutTagL1MxScaleA, false>(mL1Actual, scaleCount);
                    auto tL1SA = tla::MakeTensor(l1SABuf, scaleLayoutA, Arch::PositionL1{});
                    auto tileSA = GetTile(tensorMxScaleA, tla::MakeCoord(0, 0), tla::MakeShape(mBlockActual, scaleCount));
                    copyGmToL1MxScaleA(tL1SA, tileSA);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evSA);
                    fastSaHold_ = true;
                    needWaitSA = true;

                    if (curResA) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA1);
                        loadFastA(l1ABuf0, 0U, kBlockActual);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evA0);
                        fastResAHold_ = true;
                        needWaitResA = true;
                    }
                    cachedATag_ = aCacheTag;
                    cachedAM_ = mBlockActual;
                    cachedAK_ = kBlockActual;
                }

                // Always double-buffered Full-K ScaleB (<=40KiB @ N=256,K<=5120 or N=512,K<=2560).
                // When the prior same-fragment tile prefetched ScaleB / A[0..firstKA], skip cold loads!
                auto scaleLayoutB =
                    tla::MakeMxScaleLayout<ElementMxScaleB, LayoutTagL1MxScaleB, true>(scaleCount, nL1Actual);
                if (!fastSbPrefetched_) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evSB);
                    auto tL1SB = tla::MakeTensor(fastL1SB_[fastSbListId_], scaleLayoutB, Arch::PositionL1{});
                    auto tileSB = GetTile(tensorMxScaleB, tla::MakeCoord(0, 0), tla::MakeShape(scaleCount, nBlockActual));
                    copyGmToL1MxScaleB(tL1SB, tileSB);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evSB);
                } else {
                    fastSbPrefetched_ = false;
                }

                uint32_t aSlot = fastAListId_;
                if (!curResA) {
                    if (!fastAPrefetched_) {
                        const uint32_t firstKA = Min(fastKa, kBlockActual);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(aSlot ? evA1 : evA0);
                        loadFastA(aSlot ? l1ABuf1 : l1ABuf0, 0U, firstKA);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(aSlot ? evA1 : evA0);
                    } else {
                        fastAPrefetched_ = false;
                    }
                }

                if (needWaitSA) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evSA);
                }
                if (needWaitResA) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA0);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evSB);

                const uint8_t nFracs = static_cast<uint8_t>(nBlockActual / 16U);
                const uint8_t kStepC0 = fastN512 ? 2U : 4U;
                const uint8_t yStepMx = fastN512 ? 1U : 2U;
                const uint16_t l0K = fastN512 ? 64U : 128U;

                AscendC::LoadData2DParamsV2 pA{}, pB{};
                pA.mStep = static_cast<uint8_t>(alignedM / 16U);
                pA.kStep = kStepC0;
                pA.srcStride = static_cast<uint16_t>(alignedM / 16U);
                pA.dstStride = static_cast<uint16_t>(alignedM / 16U);
                pB.mStep = nFracs;
                pB.kStep = kStepC0;
                pB.srcStride = nFracs;
                pB.dstStride = nFracs;

                AscendC::LoadData2DMxParams mxA{}, mxB{};
                mxA.xStep = static_cast<uint8_t>(alignedM / 16U);
                mxA.yStep = yStepMx;
                mxA.dstStride = yStepMx;
                mxA.srcStride = static_cast<uint16_t>(kBlockActual / 64U);
                mxB.xStep = nFracs;
                mxB.yStep = yStepMx;
                mxB.dstStride = yStepMx;
                mxB.srcStride = static_cast<uint16_t>(kBlockActual / 64U);

                AscendC::MmadParams mp{};
                mp.m = static_cast<uint16_t>(mBlockActual);
                mp.n = static_cast<uint16_t>(nBlockActual);
                mp.k = l0K;
                mp.disableGemv = true;

                const uint32_t kSteps = kBlockActual / kb;
                // Place next-tile ScaleB prefetch on kIdx==1 (idle PIPE_MTE2 K-step when fastKa >= 2*kb)
                // so kIdx==0's A prefetch never stalls while ScaleB(nextN) still has 7..18 K-steps to land.
                const uint32_t sbPrefetchKIdx = (kSteps >= 3U) ? 1U : 0U;
                uint32_t aStart = 0U;
                uint16_t kPosA = 0U, yPos = 0U;
                auto& sbSlotBuf = fastL1SB_[fastSbListId_];

                for (uint32_t kIdx = 0U; kIdx < kSteps; ++kIdx) {
                    const uint32_t kOff = kIdx * kb;
                    if (!curResA && kOff == aStart) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(aSlot ? evA1 : evA0);
                        kPosA = 0U;
                        if (aStart + fastKa < kBlockActual) {
                            const uint32_t nextSlot = aSlot ^ 1U;
                            const uint32_t nextKA = Min(fastKa, kBlockActual - (aStart + fastKa));
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextSlot ? evA1 : evA0);
                            loadFastA(nextSlot ? l1ABuf1 : l1ABuf0, aStart + fastKa, nextKA);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextSlot ? evA1 : evA0);
                        } else if (hasNextSameFrag && tagValid) {
                            // Overlap next same-fragment tile's A[0..fastKa] with the final A chunk.
                            const uint32_t nextSlot = aSlot ^ 1U;
                            const uint32_t nextKA = Min(fastKa, kBlockActual);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextSlot ? evA1 : evA0);
                            loadFastA(nextSlot ? l1ABuf1 : l1ABuf0, 0U, nextKA);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextSlot ? evA1 : evA0);
                            fastAPrefetched_ = true;
                        }
                    }
                    // Issue next same-fragment tile's Full-K ScaleB prefetch on a PIPE_MTE2-idle K-step.
                    if (hasNextSameFrag && tagValid && kIdx == sbPrefetchKIdx) {
                        const uint32_t nextSbSlot = fastSbListId_ ^ 1U;
                        const int32_t evSBNext = L1BEv(1U + nextSbSlot);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evSBNext);
                        auto tL1SBNext = tla::MakeTensor(fastL1SB_[nextSbSlot], scaleLayoutB, Arch::PositionL1{});
                        auto tileSBNext =
                            GetTile(nextTensorMxScaleB, tla::MakeCoord(0, 0), tla::MakeShape(scaleCount, nBlockActual));
                        copyGmToL1MxScaleB(tL1SBNext, tileSBNext);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evSBNext);
                        fastSbPrefetched_ = true;
                    }

                    AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIV_SYNC_AIC_FLAG + l1BListId);
                    auto& curL1A = (curResA || aSlot == 0U) ? l1ABuf0 : l1ABuf1;
                    auto& curL1B = l1BTensorList[l1BListId];

                    for (uint32_t sub = 0U; sub < 2U; ++sub) {
                        pA.kStartPosition = kPosA;
                        pB.kStartPosition = static_cast<uint16_t>(sub * kStepC0);
                        mxA.yStartPosition = yPos;
                        mxB.yStartPosition = yPos;

                        const int32_t l0Ev = L0AEv(l0AListId);
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Ev);
                        AscendC::LoadData(l0ATensorList[l0AListId], curL1A, l1SABuf, pA, mxA);
                        AscendC::LoadData(l0BTensorList[l0BListId], curL1B, sbSlotBuf, pB, mxB);
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Ev);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Ev);

                        mp.cmatrixInitVal = (kIdx == 0U && sub == 0U);
                        mp.unitFlag = (kIdx == kSteps - 1U && sub == 1U) ? 0b11 : 0b10;
                        AscendC::Mmad(l0CTensorList[l0CListId], l0ATensorList[l0AListId], l0BTensorList[l0BListId], mp);

                        l0BListId = (l0BListId + 1U < L0B_STAGES) ? (l0BListId + 1U) : 0U;
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Ev);
                        l0AListId = (l0AListId + 1U < L0A_STAGES) ? (l0AListId + 1U) : 0U;

                        kPosA += kStepC0;
                        yPos += yStepMx;
                    }

                    AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + l1BListId);
                    l1BListId = (l1BListId + 1U == L1B_STAGES) ? 0U : (l1BListId + 1U);

                    const uint32_t nextK = kOff + kb;
                    if (!curResA && (nextK == kBlockActual || nextK >= aStart + fastKa)) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aSlot ? evA1 : evA0);
                        aSlot ^= 1U;
                        aStart += fastKa;
                    }
                }

                fastAListId_ = aSlot;
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evSB);
                fastSbListId_ ^= 1U;
                if (!tagValid) {
                    ReleaseFastCache();
                }

                copyL0CToDst.params.scale = 64;
                if constexpr (RowIO::kMayOutputToUb) {
                    if (rowIO.storeToUb) {
                        rowIO.StoreUb(tensorL0C, mBlockActual, nBlockActual);
                        return;
                    }
                }
                copyL0CToDst(tensorC, tensorL0C, 0b11);
                return;
            }
        }

        if (lastPathFast_) {
            ReleaseFastCache();
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(7);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(7);
            lastPathFast_ = false;
        }

        if constexpr (!ENABLE_UNIT_FLAG) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0CEv(l0CListId));
        }

        const uint32_t kL1Loop = CeilDiv(kBlockActual, kb);
        for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; ++kL1Idx) {
            const uint32_t kOffset = kL1Idx * kb;
            const uint32_t kL1Actual = Min(kb, kBlockActual - kOffset);
            const uint32_t aStart = kOffset / ka * ka;
            const uint32_t aActual = Min(ka, kBlockActual - aStart);
            // Scale buffers have their own lifetime: neither A nor B window release
            // permits overwriting scales that are still used by this 4096-K window.
            const uint32_t scaleStart = kOffset / l1ScaleTileK * l1ScaleTileK;
            const uint32_t scaleActual = Min(l1ScaleTileK, kBlockActual - scaleStart);
            const uint32_t scaleCount = CeilDiv<MX_BASEK_FACTOR>(scaleActual) * 2U;
            auto scaleLayoutA =
                tla::MakeMxScaleLayout<ElementMxScaleA, LayoutTagL1MxScaleA, false>(mL1Actual, scaleCount);
            auto scaleLayoutB =
                tla::MakeMxScaleLayout<ElementMxScaleB, LayoutTagL1MxScaleB, true>(scaleCount, nL1Actual);
            if (kOffset == scaleStart) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1BEv(l1MxScaleAListId));
                auto tensorL1MxScaleA =
                    tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListId], scaleLayoutA, Arch::PositionL1{});
                auto tensorL1MxScaleB =
                    tla::MakeTensor(l1MxScaleBTensorList[l1MxScaleBListId], scaleLayoutB, Arch::PositionL1{});
                auto tileScaleA = GetTile(tensorMxScaleA, tla::MakeCoord(0, scaleStart / MX_SCALE_GROUP_NUM),
                                          tla::MakeShape(mBlockActual, scaleCount));
                auto tileScaleB = GetTile(tensorMxScaleB, tla::MakeCoord(scaleStart / MX_SCALE_GROUP_NUM, 0),
                                          tla::MakeShape(scaleCount, nBlockActual));
                copyGmToL1MxScaleA(tensorL1MxScaleA, tileScaleA);
                copyGmToL1MxScaleB(tensorL1MxScaleB, tileScaleB);
            }

            // Compact runtime shape uses the enlarged A slot without padding M to 256.
            auto tensorL1A =
                tla::MakeTensor(l1ATensorList[l1AListId],
                                tla::MakeLayout<ElementA, LayoutTagL1A>(mL1Actual, RoundUp<MX_BASEK_FACTOR>(aActual)),
                                Arch::PositionL1{});
            if (kL1Idx == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(l1AListId));
                auto tensorTileA = GetTile(tensorA, tla::MakeCoord(0, aStart), tla::MakeShape(mBlockActual, aActual));
                if constexpr (RowIO::kGatherInput) {
                    rowIO.Gather(tensorL1A, rowBegin, mBlockActual, aStart, aActual);
                } else {
                    copyGmToL1A(tensorL1A, tensorTileA);
                }
                InitZeroInL1A(tensorL1A, tla::MakeShape(mL1Actual, aActual));
            }

            auto tensorL1B = tla::MakeTensor(
                l1BTensorList[l1BListId], tla::MakeLayout<ElementB, LayoutTagL1B>(kb, nL1Actual), Arch::PositionL1{});
            // Only an incomplete 64-K MX group needs MTE2 padding after AIV0's store.
            // Aligned blocks wait on MTE1, leaving MTE2 free to prefetch A/scales.
            if (kL1Actual % MX_BASEK_FACTOR != 0U) {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE2>(AIV_SYNC_AIC_FLAG + l1BListId);
                if (dualAiv) {
                    AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE2>(AIV_SYNC_AIC_FLAG +
                                                                             Buffers::Aiv1FlagOffset + l1BListId);
                }
                InitZeroInL1B(tensorL1B, tla::MakeShape(kL1Actual, nL1Actual));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(L1A_STAGES + L1B_STAGES);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(L1A_STAGES + L1B_STAGES);
            } else {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIV_SYNC_AIC_FLAG + l1BListId);
                if (dualAiv) {
                    AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIV_SYNC_AIC_FLAG +
                                                                             Buffers::Aiv1FlagOffset + l1BListId);
                }
            }
            // Wait for A/scales MTE2 loads ONLY when this K-window starts a new A or scale tile.
            if (kOffset == aStart || kOffset == scaleStart) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
            }
            auto tensorL1MxScaleA =
                tla::MakeTensor(l1MxScaleATensorList[l1MxScaleAListId], scaleLayoutA, Arch::PositionL1{});
            auto tensorL1MxScaleB =
                tla::MakeTensor(l1MxScaleBTensorList[l1MxScaleBListId], scaleLayoutB, Arch::PositionL1{});
            const uint32_t l0kOffset = kOffset - scaleStart;
            const uint32_t kL0Loop = CeilDiv<L0_TILE_K>(kL1Actual);

            // 当前窗的完成通知先排入MTE1，再获取下一A槽。这样下一槽
            // empty等待不会挡住当前窗消费；源属于当前已ready的M-group。
            // 仅预取下一KA窗口，跨tile/专家的资源游标仍由原上下文管理。
            const uint32_t prefetchNextK = kOffset + kL1Actual;
            if (prefetchNextK < kBlockActual && prefetchNextK % ka == 0U) {
                const uint32_t nextSlot = (l1AListId + 1U) % L1A_STAGES;
                const uint32_t nextActual = Min(ka, kBlockActual - prefetchNextK);
                auto nextA = tla::MakeTensor(
                    l1ATensorList[nextSlot],
                    tla::MakeLayout<ElementA, LayoutTagL1A>(mL1Actual, RoundUp<MX_BASEK_FACTOR>(nextActual)),
                    Arch::PositionL1{});
                auto nextTile =
                    GetTile(tensorA, tla::MakeCoord(0, prefetchNextK), tla::MakeShape(mBlockActual, nextActual));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(nextSlot));
                if constexpr (RowIO::kGatherInput)
                    rowIO.Gather(nextA, rowBegin, mBlockActual, prefetchNextK, nextActual);
                else
                    copyGmToL1A(nextA, nextTile);
                InitZeroInL1A(nextA, tla::MakeShape(mL1Actual, nextActual));
            }

            for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                uint32_t kL0Actual = (kL0Idx < kL0Loop - 1) ? L0_TILE_K : (kL1Actual - kL0Idx * L0_TILE_K);

                // mmad k must be multiples of 64 when mx type
                kL0Actual = RoundUp<MX_BASEK_FACTOR>(kL0Actual);

                // Locate the current tile on L0A
                auto layoutAInL0 = tla::MakeLayout<ElementL0A, LayoutTagL0A>(mL1Actual, kL0Actual);
                auto tensorL0A = tla::MakeTensor(l0ATensorList[l0AListId], layoutAInL0, Arch::PositionL0A{});

                // Locate the current tile of matrix A on L1
                auto tensorTileL1A = GetTile(tensorL1A, tla::MakeCoord(0, kOffset - aStart + kL0Idx * L0_TILE_K),
                                             tla::MakeShape(mL1Actual, kL0Actual));

                // Locate the current tile of matrix mxScaleA on L1
                auto tensorTileL1MxScaleA =
                    GetTile(tensorL1MxScaleA, tla::MakeCoord(0, (l0kOffset + kL0Idx * L0_TILE_K) / MX_SCALE_GROUP_NUM),
                            tla::MakeShape(mL1Actual, CeilDiv<MX_SCALE_GROUP_NUM>(kL0Actual)));

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(L0AEv(l0AListId));

                // Load current tile from L1 to L0A
                copyL1ToL0A(tensorL0A, tensorTileL1A, tensorTileL1MxScaleA);

                // Locate the current tile on L0B
                auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(kL0Actual, nL1Actual);
                auto tensorL0B = tla::MakeTensor(l0BTensorList[l0BListId], layoutBInL0, Arch::PositionL0B{});

                // Locate the current tile of matrix mxScaleB on L1
                auto tensorTileL1B =
                    GetTile(tensorL1B, tla::MakeCoord(kL0Idx * L0_TILE_K, 0), tla::MakeShape(kL0Actual, nL1Actual));

                // Locate the current tile of matrix mxScaleB on L1
                auto tensorTileL1MxScaleB =
                    GetTile(tensorL1MxScaleB, tla::MakeCoord((l0kOffset + kL0Idx * L0_TILE_K) / MX_SCALE_GROUP_NUM, 0),
                            tla::MakeShape(CeilDiv<MX_SCALE_GROUP_NUM>(kL0Actual), nL1Actual));

                // Wait for mmad finished
                // The shared A/B slot was acquired before loading A.

                // Load current tile from L1 to L0B
                copyL1ToL0B(tensorL0B, tensorTileL1B, tensorTileL1MxScaleB);

                bool initC = ((kL1Idx == 0) && (kL0Idx == 0));

                // Notify to do mmad
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(L0CEv(l0CListId));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(L0CEv(l0CListId));

                // If the unit flag is enabled, the unit flag is set according to the calculation progress
                uint8_t unitFlag = 0b00;
                if constexpr (ENABLE_UNIT_FLAG && !RowIO::kScatterOutput) {
                    if ((kL1Idx == kL1Loop - 1) && (kL0Idx == kL0Loop - 1)) {
                        unitFlag = 0b11;
                    } else {
                        unitFlag = 0b10;
                    }
                }
                tileMmad(tensorL0C, tensorL0A, tensorL0B, mL1Actual, nL1Actual, kL0Actual, initC, unitFlag);

                // Notify to move the next L0B tile
                // One M_MTE1 token releases both operands after MMAD.
                l0BListId = (l0BListId + 1 < L0B_STAGES) ? (l0BListId + 1) : 0;

                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(L0AEv(l0AListId));
                l0AListId = (l0AListId + 1 < L0A_STAGES) ? (l0AListId + 1) : 0;
            }

            const uint32_t nextK = kOffset + kL1Actual;
            if (nextK == kBlockActual || nextK % ka == 0U) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(l1AListId));
                l1AListId = (l1AListId + 1) % L1A_STAGES;
            }
            AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + l1BListId);
            if (dualAiv) {
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE1>(AIC_SYNC_AIV_FLAG + Buffers::Aiv1FlagOffset +
                                                                        l1BListId);
            }
            l1BListId = (l1BListId + 1) % L1B_STAGES;
            if (nextK == kBlockActual || nextK % l1ScaleTileK == 0U) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1BEv(l1MxScaleAListId));
                l1MxScaleAListId = (l1MxScaleAListId + 1) % SCALE_STAGES;
                l1MxScaleBListId = (l1MxScaleBListId + 1) % SCALE_STAGES;
            }
        }
        // copy block out
        copyL0CToDst.params.scale = 64;
        if constexpr (RowIO::kMayOutputToUb) {
            static_assert(ENABLE_UNIT_FLAG, "Direct UB output uses the unit-flag pipeline");
            if (rowIO.storeToUb) {
                rowIO.StoreUb(tensorL0C, mBlockActual, nBlockActual);
                return;
            }
        }
        if constexpr (RowIO::kScatterOutput) {
            static_assert(!ENABLE_UNIT_FLAG, "Segmented output requires ordinary L0C layout and explicit FIX events");
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0CEv(l0CListId));
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0CEv(l0CListId));
            rowIO.Scatter(copyL0CToDst, tensorC, tensorL0C, rowBegin, mBlockActual, columnBegin, nBlockActual);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0CEv(l0CListId));
            l0CListId = (l0CListId + 1 < L0C_STAGES) ? (l0CListId + 1) : 0;
        } else if constexpr (!ENABLE_UNIT_FLAG) {
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0CEv(l0CListId));
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0CEv(l0CListId));
            copyL0CToDst(tensorC, tensorL0C);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0CEv(l0CListId));
            l0CListId = (l0CListId + 1 < L0C_STAGES) ? (l0CListId + 1) : 0;
        } else {
            copyL0CToDst(tensorC, tensorL0C, 0b11);
        }
    }

protected:
    template <class TensorL1, class Shape>
    CATLASS_DEVICE void InitZeroInL1A(TensorL1& tensorL1, Shape actualShape)
    {
        constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<typename TensorL1::Element>::value;
        const uint32_t mL1Actual = tla::get<0>(actualShape);
        const uint32_t kL1Actual = tla::get<1>(actualShape);

        uint32_t alignKL1 = RoundUp<MX_BASEK_FACTOR>(kL1Actual);
        uint32_t validKL1 = kL1Actual;
        if constexpr (tla::detail::iszN<typename TensorL1::Element, typename TensorL1::Layout>::value) {
            validKL1 = RoundUp<ELE_NUM_PER_C0>(kL1Actual);
        }
        uint32_t padKL1 = alignKL1 - validKL1;
        if (padKL1 > 0) {
            AscendC::InitConstValueParams<uint16_t> initConstValueParams;

            if constexpr (tla::detail::iszN<typename TensorL1::Element, typename TensorL1::Layout>::value) {
                initConstValueParams.repeatTimes = 1;
                initConstValueParams.blockNum = mL1Actual;
                initConstValueParams.initValue = 0;
                initConstValueParams.dstGap = 0;
            } else {
                initConstValueParams.repeatTimes = CeilDiv<ELE_NUM_PER_C0>(mL1Actual);
                initConstValueParams.blockNum = padKL1;
                initConstValueParams.initValue = 0;
                initConstValueParams.dstGap = tla::get<0, 1>(tensorL1.stride()) / ELE_NUM_PER_C0 - padKL1;
            }

            auto offset = tensorL1.layout()(tla::MakeCoord(0, validKL1));
            auto srcUint16 = tensorL1.data()[offset].template ReinterpretCast<uint16_t>();
            InitConstValue(srcUint16, initConstValueParams);
        }
    }

    template <class TensorL1, class Shape>
    CATLASS_DEVICE void InitZeroInL1B(TensorL1& tensorL1, Shape actualShape)
    {
        constexpr uint32_t ELE_NUM_PER_C0 = BytesToBits(BYTE_PER_C0) / SizeOfBits<typename TensorL1::Element>::value;
        const uint32_t kL1Actual = tla::get<0>(actualShape);
        const uint32_t nL1Actual = tla::get<1>(actualShape);

        uint32_t alignKL1 = RoundUp<MX_BASEK_FACTOR>(kL1Actual);
        uint32_t validKL1 = kL1Actual;
        if constexpr (tla::detail::isnZ<typename TensorL1::Element, typename TensorL1::Layout>::value) {
            validKL1 = RoundUp<ELE_NUM_PER_C0>(kL1Actual);
        }
        uint32_t padKL1 = alignKL1 - validKL1;
        if (padKL1 > 0) {
            AscendC::InitConstValueParams<uint16_t> initConstValueParams;

            if constexpr (tla::detail::iszN<typename TensorL1::Element, typename TensorL1::Layout>::value) {
                initConstValueParams.repeatTimes = CeilDiv<ELE_NUM_PER_C0>(nL1Actual);
                initConstValueParams.blockNum = padKL1;
                initConstValueParams.initValue = 0;
                initConstValueParams.dstGap = tla::get<1, 1>(tensorL1.stride()) / ELE_NUM_PER_C0 - padKL1;
            } else {
                initConstValueParams.repeatTimes = 1;
                initConstValueParams.blockNum = nL1Actual;
                initConstValueParams.initValue = 0;
                initConstValueParams.dstGap = 0;
            }

            auto offset = tensorL1.layout()(tla::MakeCoord(validKL1, 0));
            auto srcUint16 = tensorL1.data()[offset].template ReinterpretCast<uint16_t>();
            InitConstValue(srcUint16, initConstValueParams);
        }
    }

    CATLASS_DEVICE static inline constexpr int32_t L1AEv(uint32_t i) { return static_cast<int32_t>(i); }
    CATLASS_DEVICE static inline constexpr int32_t L1BEv(uint32_t i) { return static_cast<int32_t>(i + L1A_STAGES); }
    CATLASS_DEVICE static inline constexpr int32_t L0AEv(uint32_t i) { return static_cast<int32_t>(i); }
    CATLASS_DEVICE static inline constexpr int32_t L0CEv(uint32_t i) { return static_cast<int32_t>(i); }

    CATLASS_DEVICE void ReleaseFastCache()
    {
        if (fastSbPrefetched_) {
            const int32_t ev = L1BEv(1U + fastSbListId_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev);
            fastSbPrefetched_ = false;
        }
        if (fastAPrefetched_) {
            const int32_t ev = L1AEv(fastAListId_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev);
            fastAPrefetched_ = false;
        }
        if (fastSaHold_) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1BEv(0));
            fastSaHold_ = false;
        }
        if (fastResAHold_) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(0));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(L1AEv(1));
            fastResAHold_ = false;
        }
        cachedATag_ = UINT64_MAX;
    }

    // Multi-stage tensors list (lean footprint: aliases fastL1A128/SA128 onto legacy slots).
    AscendC::LocalTensor<ElementA> l1ATensorList[L1A_STAGES];
    AscendC::LocalTensor<ElementA> fastL1A64_1_;
    AscendC::LocalTensor<ElementB> l1BTensorList[L1B_STAGES];
    AscendC::LocalTensor<ElementMxScaleA> l1MxScaleATensorList[SCALE_STAGES];
    AscendC::LocalTensor<ElementMxScaleA> fastL1SA64_;
    AscendC::LocalTensor<ElementMxScaleB> l1MxScaleBTensorList[SCALE_STAGES];
    AscendC::LocalTensor<ElementMxScaleB> fastL1SB_[2];
    AscendC::LocalTensor<ElementL0A> l0ATensorList[L0A_STAGES];
    AscendC::LocalTensor<ElementL0B> l0BTensorList[L0B_STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensorList[L0C_STAGES];

    bool active_ = false;
    bool fastSaHold_ = false;
    bool fastResAHold_ = false;
    bool fastSbPrefetched_ = false;
    bool fastAPrefetched_ = false;
    bool fastLayoutInit_ = false;
    bool fastLastSmall64_ = false;
    bool lastPathFast_ = false;
    uint32_t fastAListId_{0};
    uint32_t fastSbListId_{0};
    uint64_t cachedATag_ = UINT64_MAX;
    uint32_t cachedAM_ = 0U;
    uint32_t cachedAK_ = 0U;

    // The id of current stage
    uint32_t l1AListId{0};
    uint32_t l1BListId{0};
    uint32_t l0AListId{0};
    uint32_t l0BListId{0};
    uint32_t l0CListId{0};

    uint32_t l1MxScaleAListId{0};  // scale id only used in Mmad3
    uint32_t l1MxScaleBListId{0};

    constexpr static uint8_t AIC_SYNC_AIV_MODE = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = Buffers::BFull;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = Buffers::BEmpty;

    TileMmad tileMmad;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL1ToBT copyL1ToBT;
};

#endif  // (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)

}  // namespace Catlass::Gemm::Block

#endif  // MEGA_MOE_CATLASS_BLOCK_MMAD_A8W4_HPP
