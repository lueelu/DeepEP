/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See csrc/catccos_overlay/LICENSE in the source tree and licenses/catccos/LICENSE in the wheel.
 */
// Modified by zhu-mingzhe71 2026

#ifndef CATCCOS_DGEMM_KERNEL_ASCEND950_ALLTOALLV_GROUPED_MATMUL_HPP
#define CATCCOS_DGEMM_KERNEL_ASCEND950_ALLTOALLV_GROUPED_MATMUL_HPP

#include <type_traits>

#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"

#include "catccos/catccos.hpp"
#include "catccos/comm/tile/udma_striped_peer.hpp"
#include "catccos/dgemm/kernel/alltoallv_gmm_expert_rows.hpp"
#include "catccos/dgemm/moe_route_metadata.hpp"
#include "catccos/dgemm/forward_stage_schedule.hpp"
#include "catccos/layout/dist_matrix.hpp"
#ifdef ENABLE_TIMER
#include "AscendTimer_device.hpp"
#endif

namespace Catccos::DGemm::Kernel {

using Catlass::GemmCoord;
using Catlass::MatrixCoord;

template <bool Enabled, class BlockExport>
class AllToAllVExportPipeline {
public:
    template <class Resource, class BlockCommParams>
    CATLASS_DEVICE AllToAllVExportPipeline(Resource&, BlockCommParams const&)
    {
    }
};

template <class BlockExport>
class AllToAllVExportPipeline<true, BlockExport> {
public:
    template <class Resource, class BlockCommParams>
    CATLASS_DEVICE AllToAllVExportPipeline(Resource& resource, BlockCommParams const& commParams)
        : blockExport(resource, MakeParams(commParams))
    {
    }

    CATLASS_DEVICE
    void InitBlockLoop()
    {
        blockExport.InitBlockLoop();
    }

    CATLASS_DEVICE
    void FinalizeBlockLoop()
    {
        blockExport.FinalizeBlockLoop();
    }

    CATLASS_DEVICE
    BlockExport& GetBlockExport()
    {
        return blockExport;
    }

private:
    template <class BlockCommParams>
    CATLASS_DEVICE static typename BlockExport::Params MakeParams(BlockCommParams const& commParams)
    {
        typename BlockExport::TileRemoteCopy::Params exportTileParams{commParams.TileShape()};
        return typename BlockExport::Params{commParams.BlockShape(), exportTileParams};
    }

    BlockExport blockExport;
};

template <bool EXPORT_ALLTOALLV_, class ElementA_>
struct AllToAllVExportParams {
    CATLASS_HOST_DEVICE
    AllToAllVExportParams(GM_ADDR = nullptr) {}
};

template <class ElementA_>
struct AllToAllVExportParams<true, ElementA_> {
    __gm__ ElementA_* ptrAllToAllVOutput;

    CATLASS_HOST_DEVICE
    AllToAllVExportParams(GM_ADDR ptrAllToAllVOutput_ = nullptr)
        : ptrAllToAllVOutput(reinterpret_cast<__gm__ ElementA_*>(ptrAllToAllVOutput_))
    {
    }
};

template <class ProblemShape_, class BlockMmad_, class BlockComm_, class BlockMmadScheduler_, class BlockCommScheduler_,
          uint32_t WORKSPACE_STAGES_, bool USE_UDMA_PEER_SERIAL_SCHEDULE_ = false, bool EXPORT_ALLTOALLV_ = false,
          class BlockExport_ = void, bool USE_GM_SCHEDULER_ = true>
class Ascend950AllToAllVGroupedMatmul {
public:
    using ProblemShape = ProblemShape_;
    using BlockMmad = BlockMmad_;
    using ArchTag = typename BlockMmad::ArchTag;
    using L1TileShape = typename BlockMmad::L1TileShape;
    using ElementA = typename BlockMmad::ElementA;
    using LayoutA = typename BlockMmad::LayoutA;
    using ElementB = typename BlockMmad::ElementB;
    using LayoutB = typename BlockMmad::LayoutB;
    using ElementC = typename BlockMmad::ElementC;
    using LayoutC = typename BlockMmad::LayoutC;

    using BlockComm = BlockComm_;
    using BlockCommParams = typename BlockComm::Params;

    using LayoutTagA = typename BlockMmad::TileCopy::LayoutTagA;
    using LayoutTagB = typename BlockMmad::TileCopy::LayoutTagB;
    using LayoutTagC = typename BlockMmad::TileCopy::LayoutTagC;

    using BlockMmadScheduler = BlockMmadScheduler_;
    using BlockCommScheduler = BlockCommScheduler_;
    using BlockExport = BlockExport_;
    static constexpr uint32_t WORKSPACE_STAGES = WORKSPACE_STAGES_;
    static constexpr bool USE_UDMA_PEER_SERIAL_SCHEDULE = USE_UDMA_PEER_SERIAL_SCHEDULE_;
    static constexpr bool EXPORT_ALLTOALLV = EXPORT_ALLTOALLV_;
    static constexpr bool USE_GM_SCHEDULER = USE_GM_SCHEDULER_;
    static constexpr bool AB_FORWARD = USE_GM_SCHEDULER && USE_UDMA_PEER_SERIAL_SCHEDULE && !EXPORT_ALLTOALLV;
#if DEEPEP_AB_VARIANT == 2
    static constexpr uint32_t DATA_SLOTS = AB_FORWARD ? 4 : WORKSPACE_STAGES;
#else
    static constexpr uint32_t DATA_SLOTS = WORKSPACE_STAGES;
#endif
    static constexpr uint32_t LOCAL_FLAG = WORKSPACE_STAGES;
    static_assert(!EXPORT_ALLTOALLV || WORKSPACE_STAGES >= 2,
                  "Pipelined AllToAllV export requires at least two staging buffers");
    static_assert(!EXPORT_ALLTOALLV || USE_UDMA_PEER_SERIAL_SCHEDULE,
                  "Pipelined AllToAllV export requires the two-subcore UDMA schedule");
    static constexpr uint32_t L1_TILE_M = tla::get<0>(L1TileShape{});
    static constexpr uint32_t L1_TILE_N = tla::get<1>(L1TileShape{});
    static constexpr uint32_t L1_TILE_K = tla::get<2>(L1TileShape{});

    using ExportParams = AllToAllVExportParams<EXPORT_ALLTOALLV, ElementA>;

    struct Params : ExportParams {
        ProblemShape problemShape;
        uint32_t commInterval;
        uint32_t stageRows;
        __gm__ MoeRouteMetadata const* routeMetadata;
        __gm__ ElementA* ptrA;
        LayoutA layoutA;
        __gm__ ElementB* ptrB;
        LayoutB layoutB;
        __gm__ ElementC* ptrC;
        LayoutC layoutC;
        LayoutTagA layoutTagA;
        LayoutTagB layoutTagB;
        GM_ADDR ptrSymmetric;
        // Ordinary local GM, one private scheduling table per AIC.
        GM_ADDR ptrSchedulerWorkspace{nullptr};
        GM_ADDR syncMmadFinish;
        GM_ADDR syncCommFinish;
        uint32_t exportCoreCount;
        uint32_t selfCopyCores;
        uint32_t ranksPerNode;
        uint32_t dataSlots{WORKSPACE_STAGES};
        ForwardResident resident{};
        uint32_t localCopyColumns{0};  // Zero preserves the original k0-sized local tile.
        BlockCommParams blockCommParams;

        CATLASS_HOST_DEVICE
        Params() {};

        CATLASS_HOST_DEVICE
        Params(ProblemShape const& problemShape_, uint32_t commInterval_, GM_ADDR ptrA_, LayoutA const& layoutA_,
               GM_ADDR ptrB_, LayoutB const& layoutB_, GM_ADDR ptrC_, LayoutC const& layoutC_, LayoutTagA layoutTagA_,
               LayoutTagB layoutTagB_, GM_ADDR ptrSymmetric_, GM_ADDR syncMmadFinish_, GM_ADDR syncCommFinish_,
               BlockCommParams const& allToAllVGmmParams_, GM_ADDR ptrAllToAllVOutput_ = nullptr,
               GM_ADDR ptrRouteMetadata_ = nullptr, uint32_t stageRows_ = 0, uint32_t exportCoreCount_ = 0,
               uint32_t selfCopyCores_ = 0, uint32_t ranksPerNode_ = 0)
            : ExportParams(ptrAllToAllVOutput_),
              problemShape(problemShape_),
              commInterval(commInterval_),
              stageRows(stageRows_),
              routeMetadata(reinterpret_cast<__gm__ MoeRouteMetadata const*>(ptrRouteMetadata_)),
              ptrA(reinterpret_cast<__gm__ ElementA*>(ptrA_)),
              layoutA(layoutA_),
              ptrB(reinterpret_cast<__gm__ ElementB*>(ptrB_)),
              layoutB(layoutB_),
              ptrC(reinterpret_cast<__gm__ ElementC*>(ptrC_)),
              layoutC(layoutC_),
              layoutTagA(layoutTagA_),
              layoutTagB(layoutTagB_),
              ptrSymmetric(ptrSymmetric_),
              syncMmadFinish(syncMmadFinish_),
              syncCommFinish(syncCommFinish_),
              exportCoreCount(exportCoreCount_),
              selfCopyCores(selfCopyCores_),
              ranksPerNode(ranksPerNode_),
              blockCommParams(allToAllVGmmParams_)
        {
        }
    };

    /// User-facing arguments
    struct Arguments {
        Catlass::GemmCoord gemmShape;
        uint32_t rankIdx;
        uint32_t rankSize;
        uint32_t commInterval;
        uint32_t epSize;
        uint32_t expertNum;
        // Exact route-dependent GMM output capacity supplied by the PyTorch wrapper.
        uint32_t outputRows;
        GM_ADDR ptrA;
        GM_ADDR ptrB;
        GM_ADDR ptrC;
        GM_ADDR ptrLocalTokensPerExpert;
        GM_ADDR ptrGlobalTokensPerLocalExpert;
        GM_ADDR ptrSymmetric;
        Catlass::MatrixCoord commBlockShape;
        Catlass::MatrixCoord commTileShape;
        GM_ADDR ptrAllToAllVOutput{nullptr};
        GM_ADDR ptrRouteMetadata{nullptr};
        uint32_t stageRows{0};
        uint32_t exportCoreCount{0};
        uint32_t selfCopyCores{0};
        uint32_t ranksPerNode{0};
        uint64_t symmetricDataBytes{400ULL * 1024 * 1024};
    };

    static Params ToUnderlyingArguments(Arguments const& args, uint8_t* workspace = nullptr)
    {
        LayoutTagA tagA{args.gemmShape.m(), args.gemmShape.k()};
        LayoutTagB tagB{args.gemmShape.k(), args.gemmShape.n()};
        LayoutTagC tagC{args.outputRows, args.gemmShape.n()};

        auto layoutA = tla::MakeLayoutFromTag(tagA);
        auto layoutB = tla::MakeLayoutFromTag(tagB);
        auto layoutC = tla::MakeLayoutFromTag(tagC);

        ProblemShape problemShape{args.gemmShape,
                                  args.rankSize,
                                  args.rankIdx,
                                  args.epSize,
                                  args.expertNum,
                                  args.ptrLocalTokensPerExpert,
                                  args.ptrGlobalTokensPerLocalExpert};

        typename BlockComm::TileRemoteCopy::Params tileParams{args.commTileShape};
        BlockCommParams blockCommParams{args.commBlockShape, tileParams};

        constexpr size_t SYNC_UNIT_SIZE = 4 * sizeof(int64_t);
        uint64_t symmetricOffset = 0;
        auto gmSymmetric = args.ptrSymmetric + symmetricOffset;
        symmetricOffset += args.symmetricDataBytes;
        auto syncMmadFinish = args.ptrSymmetric + symmetricOffset;
        symmetricOffset += SYNC_UNIT_SIZE;
        auto syncCommFinish = args.ptrSymmetric + symmetricOffset;

        return Params(problemShape, args.commInterval, args.ptrA, layoutA, args.ptrB, layoutB, args.ptrC, layoutC, tagA,
                      tagB, gmSymmetric, syncMmadFinish, syncCommFinish, blockCommParams, args.ptrAllToAllVOutput,
                      args.ptrRouteMetadata, args.stageRows, args.exportCoreCount, args.selfCopyCores, args.ranksPerNode);
    }

    CATLASS_DEVICE
    Ascend950AllToAllVGroupedMatmul()
    {
#ifdef ENABLE_TIMER
        __gm__ uint8_t* timer_buffer = GetTimerBuffer();
        if (timer_buffer != nullptr) {
            timer.Init(timer_buffer);
            timer.Tik();
        }
#endif
        for (uint32_t stageIdx = 0; stageIdx < WORKSPACE_STAGES; ++stageIdx) {
            flagAicFinishStore[stageIdx] = Catlass::Arch::CrossCoreFlag(stageIdx);
            flagAivFinishComm[stageIdx] = Catlass::Arch::CrossCoreFlag(stageIdx);
        }
        if constexpr (AB_FORWARD) flagAivFinishComm[LOCAL_FLAG] = Catlass::Arch::CrossCoreFlag(LOCAL_FLAG);
    }

    CATLASS_DEVICE
    ~Ascend950AllToAllVGroupedMatmul()
    {
#ifdef ENABLE_TIMER
        timer.Tok<Overwrite>(AscendTimer::KERNEL_TIMING_IDX);
#endif
    }

    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(Params const& params);

    CATLASS_DEVICE static uint32_t FirstStageRows(Params const& params, uint32_t slotRows)
    {
        if constexpr (!USE_GM_SCHEDULER || !USE_UDMA_PEER_SERIAL_SCHEDULE || EXPORT_ALLTOALLV) {
            return slotRows;
        }
        const uint32_t world = params.problemShape.rankSize();
        if (params.ranksPerNode == 0 || world <= params.ranksPerNode) {
            return slotRows;
        }
        // Whole-expert cuts choose their own first transfer size. The
        // physical pitch and every fallback path keep the original layout.
        if (ForwardGPolicy::Whole && UseActiveRows(world, params.problemShape.localExpertNum(),
                                                   params.ranksPerNode)) return slotRows;
        // Short startup is paired with a cross-node slot-1 prepost. Require
        // the same packed source/destination rows as StripedPutRows, including
        // DistRowMajor's physical padding, rather than merely a topology hint.
        const uint32_t columns = params.problemShape.k();
        const MatrixCoord stageShape{slotRows, columns};
        const auto stagingLayout = layout::DistRowMajor::MakeAlignedLayout<ElementA>(stageShape, world);
        const bool packed = params.layoutTagA.GetTileLayout(stageShape).stride(0) == columns &&
                            stagingLayout.GetTileLayout(stageShape).stride(0) == columns;
        return ForwardFirstStageRows(slotRows, L1_TILE_M, WORKSPACE_STAGES, packed);
    }

    using DirectRows = ExpertRows::ActiveRows<typename BlockMmadScheduler::MoeConstraints, ProblemShape>;

    CATLASS_HOST_DEVICE static bool UseActiveRows(uint32_t ranks, uint32_t groups, uint32_t nodeSize)
    {
        return USE_GM_SCHEDULER && USE_UDMA_PEER_SERIAL_SCHEDULE && !EXPORT_ALLTOALLV &&
               nodeSize != 0 && ranks > nodeSize && DirectRows::Fits(ranks, groups);
    }

    CATLASS_DEVICE static bool SplitLanes(Params const& p)
    {
        return AB_FORWARD && ForwardAbLane::Enabled(p.problemShape.rankSize(), p.ranksPerNode,
                                                    AscendC::GetBlockNum(), p.selfCopyCores);
    }

    CATLASS_DEVICE static bool LocalHead(Params const& p)
    {
        if (p.resident.Enabled()) return p.resident.head != 0;
        // Every communicating participant uses the same topology/shape gate.
        // Preview itself emits only complete local tiles from the real counts.
        const auto& shape = p.problemShape;
        if (!SplitLanes(p) || p.ranksPerNode <= 1 ||
            !UseActiveRows(shape.rankSize(), shape.localExpertNum(), p.ranksPerNode)) return false;
        if (shape.n() > shape.k()) return true;
        if constexpr (!ForwardGPolicy::AdaptiveHead) return false;
        const uint32_t slot = p.stageRows == 0 ? p.commInterval * L1_TILE_M : p.stageRows;
        return ForwardGPolicy::PreviewWave(FirstStageRows(p, slot), p.ranksPerNode, L1_TILE_M,
                                           CeilDiv(shape.n(), L1_TILE_N), AscendC::GetBlockNum());
    }

    template <bool Direct>
    CATLASS_DEVICE static auto MakeMmadScheduler(Params const& params, uint32_t commShapeM,
                                                MatrixCoord const& blockShapeMN)
    {
        if constexpr (Direct) {
            return DirectRows{params.problemShape, commShapeM, FirstStageRows(params, commShapeM), params.resident};
        } else if constexpr (USE_GM_SCHEDULER) {
            const uint64_t schedulerOffset =
                static_cast<uint64_t>(AscendC::GetBlockIdx()) * BlockMmadScheduler::WORKSPACE_BYTES;
            GM_ADDR schedulerWorkspace = params.ptrSchedulerWorkspace + schedulerOffset;
            return BlockMmadScheduler{params.problemShape, commShapeM, blockShapeMN, schedulerWorkspace,
                FirstStageRows(params, commShapeM),
                USE_UDMA_PEER_SERIAL_SCHEDULE && !EXPORT_ALLTOALLV && params.ranksPerNode != 0};
        } else {
            return BlockMmadScheduler{params.problemShape, commShapeM, blockShapeMN};
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        if constexpr (USE_GM_SCHEDULER && USE_UDMA_PEER_SERIAL_SCHEDULE) {
            if (params.ranksPerNode != 0) {
                // Aggregation and export both read the existing staging layout.
                // Export's AIV join and the AIC credit still protect slot reuse.
                if constexpr (!EXPORT_ALLTOALLV) {
                    if (UseActiveRows(params.problemShape.rankSize(), params.problemShape.localExpertNum(),
                                      params.ranksPerNode)) {
                        RunAic<true, true>(params);
                        return;
                    }
                }
                RunAic<true>(params);
                return;
            }
        }
        RunAic<false>(params);
    }

    template <bool Aggregate, bool Direct = false>
    CATLASS_DEVICE void RunAic(Params const& params)
    {
        using Mmad = std::conditional_t<Aggregate, ExpertRows::Block<BlockMmad>, BlockMmad>;
        Mmad mmad{resource};
        uint32_t nextTask = AscendC::GetBlockIdx();

        GemmCoord blockShape = GemmCoord{L1_TILE_M, L1_TILE_N, L1_TILE_K};
        uint32_t commShapeM = params.stageRows == 0 ? params.commInterval * L1_TILE_M : params.stageRows;
        const auto& resident = params.resident;
        if (resident.Enabled()) commShapeM = resident.MaxRows();
        MatrixCoord commShape{commShapeM, params.problemShape.k()};
        auto scheduler = MakeMmadScheduler<Direct>(params, commShapeM, blockShape.GetCoordMN());

        auto rankSize = params.problemShape.rankSize();
        // Match the AIV staging stride while retaining the logical K for tail tiles.
        auto layoutComm = layout::DistRowMajor::MakeAlignedLayout<ElementA>(commShape, rankSize);
        auto layoutTagSymmetric =
            layoutComm.GetTileLayout(MatrixCoord{params.dataSlots * rankSize * commShapeM, params.problemShape.k()});
        auto layoutSymmetricRowLogicShape = Catlass::MakeCoord<int>(params.dataSlots, rankSize, commShapeM);
        auto layoutSymmetricRow = layout::AffineRankN<3>::Packed(layoutSymmetricRowLogicShape);
        auto layoutSymmetric = tla::MakeLayoutFromTag(layoutTagSymmetric);

        AscendC::GlobalTensor<ElementA> gmSymmetric;
        gmSymmetric.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(params.ptrSymmetric));
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(params.ptrB);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(params.ptrC);

        auto tensorSymmetric = tla::MakeTensor(gmSymmetric, layoutSymmetric, Catlass::Arch::PositionGM{});
        auto tensorC = tla::MakeTensor(gmC, params.layoutC, Catlass::Arch::PositionGM{});

        auto rankIdx = params.problemShape.rankIdx();

        auto commLoops = scheduler.GetCommLoops();
        const bool early = Direct && commLoops != 0 && LocalHead(params);
        const uint32_t previews = resident.PreviewCount(early, params.problemShape.n(),
                                                        params.problemShape.k(), L1_TILE_M);
        const auto lead = MakeForwardLead(resident, params.dataSlots, WORKSPACE_STAGES, previews);
        const uint32_t lag = lead.distance;
        const uint32_t localBegin = early ? rankIdx / params.ranksPerNode * params.ranksPerNode : 0;
        for (uint32_t seq = 0; seq < commLoops + previews; ++seq) {
            const bool preview = seq < previews;
            const uint32_t commIdx = preview ? 0U : seq - previews;
            scheduler.UpdateCommContext(commIdx);
            const uint32_t stageIdx = resident.Enabled() ? resident.Slot(commIdx) : commIdx % params.dataSlots;
            const uint32_t flagIdx = preview ? LOCAL_FLAG : commIdx % WORKSPACE_STAGES;
            Catlass::Arch::CrossCoreWaitFlag(flagAivFinishComm[flagIdx]);

#ifdef ENABLE_TIMER
            timer.Tik(AscendTimer::AIC);
#endif

            uint32_t firstExpert = 0;
            if constexpr (Direct && ForwardGPolicy::Continuous) firstExpert = scheduler.FirstExpert();
            if (preview && previews > 1U) firstExpert = resident.PreviewBegin(seq);
            for (uint32_t localExpertIdx = firstExpert; localExpertIdx < params.problemShape.localExpertNum(); ++localExpertIdx) {
                if constexpr (Direct && ForwardGPolicy::Continuous) {
                    if (preview && previews > 1U && localExpertIdx >= resident.PreviewEnd(seq)) break;
                    if (!scheduler.InBatch(localExpertIdx, preview)) break;
                }
                if constexpr (Aggregate) {
                    ExpertRows::RowMap<BlockMmadScheduler::MoeConstraints::RANK_SIZE_LIMIT> map;
                    uint32_t rows;
                    if constexpr (Direct) {
                        if (preview) {
                            // For narrow N, leave a short expert in the main pass
                            // unless its actual local prefix can fill one full wave.
                            uint32_t minTiles = 1;
                            if constexpr (ForwardGPolicy::AdaptiveHead) {
                                if (params.problemShape.n() <= params.problemShape.k()) {
                                    const uint32_t cols = CeilDiv(params.problemShape.n(), L1_TILE_N);
                                    minTiles = CeilDiv(AscendC::GetBlockNum(), cols);
                                }
                            }
                            rows = scheduler.Preview(map, localExpertIdx, localBegin, params.ranksPerNode,
                                                     commShapeM, L1_TILE_M, minTiles);
                        } else {
                            rows = scheduler.Emit(map, localExpertIdx, stageIdx, commShapeM, localBegin,
                                                  early && commIdx < (resident.Enabled() ? resident.head : 1U) ? params.ranksPerNode : 0);
                        }
                    } else {
                        rows = map.ReadExpert(scheduler, localExpertIdx, stageIdx, commShapeM);
                    }
                    if (rows == 0) continue;
                    auto const& layoutB = params.layoutTagB;
                    size_t localExpertOffsetB = localExpertIdx * layout::Capacity(layoutB);
                    auto tensorB = tla::MakeTensor(gmB[localExpertOffsetB], params.layoutB, Catlass::Arch::PositionGM{});
                    const uint32_t n = params.problemShape.n();
                    const uint32_t k = params.problemShape.k();
                    const uint32_t nTiles = CeilDiv(n, L1_TILE_N);
                    const uint32_t mTiles = CeilDiv(rows, L1_TILE_M);
                    const uint32_t tasks = mTiles * nTiles;
                    ExpertRows::SliceCursor cursor{};
                    uint32_t task = nextTask;
                    if constexpr (Direct && ForwardGPolicy::Continuous && BlockMmadScheduler::M_SPLIT == 1) {
                        const uint32_t cores = AscendC::GetBlockNum();
                        ForwardOpeningRun run(nextTask, cores, rows / L1_TILE_M, nTiles,
                            !preview && resident.Full() && resident.PackForward(n, k) && n % L1_TILE_N == 0U);
                        for (; run.left; run.Next()) {
                            const uint32_t column = run.column * L1_TILE_N;
                            const uint32_t tileN = Min(L1_TILE_N, n - column);
                            const uint32_t tileM = L1_TILE_M;
                            const uint32_t length = run.Length();
                            auto weight = tla::GetTile(tensorB, tla::MakeCoord(0U, column), tla::MakeShape(k, tileN));
                            ExpertRows::SliceCursor piece{};
                            for (uint32_t i = 0; i < length; ++i) {
                                const uint32_t first = (run.row + i) * L1_TILE_M;
                                const auto window = map.SliceFrom(first, tileM, piece);
                                ExpertRows::Input input{reinterpret_cast<__gm__ bfloat16_t*>(params.ptrSymmetric),
                                    window, static_cast<uint32_t>(layoutTagSymmetric.stride(0)), 0U, k};
                                ExpertRows::Output output{params.ptrC, window, n, column, tileN};
                                mmad(input, weight, output, GemmCoord{tileM, tileN, k});
                            }
                        }
                        task += run.count * cores;
                    }
                    for (; task < tasks; task += AscendC::GetBlockNum()) {
                        MatrixCoord tileCoord{task / nTiles, task % nTiles};
                        if constexpr (BlockMmadScheduler::M_SPLIT > 1) {
                            tileCoord = MatrixSwizzle<BlockMmadScheduler::M_SPLIT, 0>::GetCoord(
                                MatrixCoord{mTiles, nTiles}, task);
                        }
                        const uint32_t first = tileCoord.row() * L1_TILE_M;
                        const uint32_t column = tileCoord.column() * L1_TILE_N;
                        const uint32_t tileM = Min(L1_TILE_M, rows - first);
                        const uint32_t tileN = Min(L1_TILE_N, n - column);
                        const auto window = (Direct && BlockMmadScheduler::M_SPLIT == 1)
                            ? map.SliceFrom(first, tileM, cursor)
                            : map.Slice(first, tileM);
                        ExpertRows::Input input{reinterpret_cast<__gm__ bfloat16_t*>(params.ptrSymmetric), window,
                                                static_cast<uint32_t>(layoutTagSymmetric.stride(0)), 0U, k};
                        ExpertRows::Output output{params.ptrC, window, n, column, tileN};
                        auto weight = tla::GetTile(tensorB, tla::MakeCoord(0U, column), tla::MakeShape(k, tileN));
                        mmad(input, weight, output, GemmCoord{tileM, tileN, k});
                    }
                    nextTask = task - tasks;
                } else {
                    auto const& layoutB = params.layoutTagB;
                    size_t localExpertOffsetB = localExpertIdx * layout::Capacity(layoutB);
                    auto tensorB = tla::MakeTensor(gmB[localExpertOffsetB], params.layoutB, Catlass::Arch::PositionGM{});
                    scheduler.UpdateMmadContext(localExpertIdx);
                    auto remapperA = scheduler.GetRemapperA(commIdx, localExpertIdx);
                    auto remapperC = scheduler.GetRemapperC(commIdx, localExpertIdx);

                    for (auto iter = scheduler.Begin(); !iter.End(); iter.Next()) {
                        auto blockOffset = scheduler.GetBlockOffset(iter);

                        MatrixCoord commOffsetA{
                            layoutSymmetricRow(Catlass::MakeCoord<int>(stageIdx, blockOffset.rank(), 0)), 0};
                        auto blockOffsetA = remapperA(blockOffset);
                        MatrixCoord blockOffsetB = blockOffset.GetCoordKN();
                        auto blockOffsetC = remapperC(blockOffset);
                        auto actualBlockShape = scheduler.RemapActualBlockShape(blockOffset, remapperA, remapperC);

                        auto tensorBlockA = GetTile(
                            tensorSymmetric, tla::MakeCoord(blockOffsetA.row() + commOffsetA.row(), blockOffsetA.column()),
                            tla::MakeShape(actualBlockShape.m(), actualBlockShape.k()));
                        auto tensorBlockB = GetTile(tensorB, tla::MakeCoord(blockOffsetB.row(), blockOffsetB.column()),
                                                    tla::MakeShape(actualBlockShape.k(), actualBlockShape.n()));
                        auto tensorBlockC = GetTile(tensorC, tla::MakeCoord(blockOffsetC.row(), blockOffsetC.column()),
                                                    tla::MakeShape(actualBlockShape.m(), actualBlockShape.n()));

                        mmad(tensorBlockA, tensorBlockB, tensorBlockC, actualBlockShape);
                    }
                }
            }

#ifdef ENABLE_TIMER
            timer.Tok<Overwrite>(AscendTimer::AIC);
#endif
            if (!preview && commLoops >= lag && commIdx < commLoops - lag &&
                commIdx >= lead.firstWait - lag) {
                Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinishStore[commIdx % WORKSPACE_STAGES]);
            }
        }
    }

    template <>
    CATLASS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        BlockComm blockRemoteCopy(resource, params.blockCommParams, params.localCopyColumns);
        AllToAllVExportPipeline<EXPORT_ALLTOALLV, BlockExport> exportPipeline{resource, params.blockCommParams};

        uint32_t commShapeM = params.stageRows == 0 ? params.commInterval * L1_TILE_M : params.stageRows;
        const auto& resident = params.resident;
        if (resident.Enabled()) commShapeM = resident.MaxRows();
        MatrixCoord commShape{commShapeM, params.problemShape.k()};
        MatrixCoord blockShape = params.blockCommParams.BlockShape();
        const uint32_t firstRows = FirstStageRows(params, commShapeM);
        BlockCommScheduler scheduler{params.problemShape, commShapeM, blockShape, firstRows,
            UseActiveRows(params.problemShape.rankSize(), params.problemShape.localExpertNum(), params.ranksPerNode), params.resident};

        auto const& layoutA = params.layoutTagA;
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(params.ptrA);

        auto rankSize = params.problemShape.rankSize();
        auto layoutTagSymmetric = layout::DistRowMajor::MakeAlignedLayout<ElementA>(commShape, rankSize);
        AscendC::GlobalTensor<ElementA> gmSymmetricList[DATA_SLOTS];
        auto ptrSymmetric = reinterpret_cast<__gm__ ElementA*>(params.ptrSymmetric);
        for (uint32_t stageIdx = 0; stageIdx < (resident.Enabled() ? 1U : params.dataSlots); ++stageIdx) {
            gmSymmetricList[stageIdx].SetGlobalBuffer(ptrSymmetric + stageIdx * layout::Capacity(layoutTagSymmetric));
        }

        auto syncMmadFinish = reinterpret_cast<__gm__ int32_t*>(params.syncMmadFinish);
        auto allFinish = reinterpret_cast<__gm__ int32_t*>(params.syncCommFinish);
        // Each counter occupies its own 32-byte line inside the 4 KiB control tail.
        auto headFinish = allFinish + ForwardResident::PreviewPitch;

        uint32_t subcoreIdx = AscendC::GetSubBlockIdx();
        uint32_t aicoreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t coreCount = AscendC::GetBlockNum();
        uint32_t exportCoreCount = params.exportCoreCount == 0 ? coreCount : Min(params.exportCoreCount, coreCount);
        uint32_t availableSelfCores = coreCount >= rankSize ? coreCount - rankSize + 1 : 1;
        uint32_t selfCopyCores = params.selfCopyCores == 0 ? 1U : Min(params.selfCopyCores, availableSelfCores);
        bool isExportWorker = EXPORT_ALLTOALLV && subcoreIdx == 0 && aicoreIdx < exportCoreCount;
        bool isCommWorker = subcoreIdx == 1 && (aicoreIdx < rankSize ||
                                                (aicoreIdx >= rankSize && aicoreIdx < rankSize + selfCopyCores - 1));

        // 选择唯一的 aicore，对当前 rank 的信号地址进行初始化
        bool isRootCore = (AscendC::GetBlockIdx() == 0);
        auto rankIdx = params.problemShape.rankIdx();
        const bool early = scheduler.GetCommLoops() != 0 && LocalHead(params);
        const uint32_t previews = resident.PreviewCount(early, params.problemShape.n(),
                                                        params.problemShape.k(), L1_TILE_M);
        const auto lead = MakeForwardLead(resident, params.dataSlots, WORKSPACE_STAGES, previews);
        const uint32_t lag = lead.distance;
        const bool split = SplitLanes(params);
        if (isRootCore) {
            aclshmemx_signal_op(syncMmadFinish, 0, ACLSHMEM_SIGNAL_SET, rankIdx);
            aclshmemx_signal_op(allFinish, 0, ACLSHMEM_SIGNAL_SET, rankIdx);
            // Each segment has a private counter: a faster sender can never
            // overshoot a slower wave's exact equality test. Reset before the original barrier.
            for (uint32_t i = 0; i < previews; ++i) {
                aclshmemx_signal_op(headFinish + i * ForwardResident::PreviewPitch,
                                    0, ACLSHMEM_SIGNAL_SET, rankIdx);
            }
        }
        aclshmemx_barrier_all_vec();

        // Private to one AIV. At most two puts are issued early; completion
        // is published only on the actual round after both QPs retire.
        uint32_t prepostedPeer = rankSize, prepostedSecond = rankSize;
        uint32_t headBlocks = 0;
        uint32_t receiveAccum = 0;
        auto commLoops = scheduler.GetCommLoops();
        if constexpr (EXPORT_ALLTOALLV) {
            static_assert(!std::is_void_v<BlockExport>, "The AllToAllV export kernel requires a local GM copy block");
        }
        if constexpr (EXPORT_ALLTOALLV) {
            // Keep communication and export on different AIV subcores. UB and
            // MTE event IDs are private to an AIV subcore, so the two blocks
            // can now make progress independently without aliasing resources.
            if (isExportWorker) {
                exportPipeline.InitBlockLoop();
            } else if (isCommWorker) {
                blockRemoteCopy.InitBlockLoop();
            }
        } else {
            blockRemoteCopy.InitBlockLoop();
        }
        for (uint32_t seq = 0; seq < commLoops + previews; ++seq) {
            const bool preview = seq < previews;
            const uint32_t commIdx = preview ? 0U : seq - previews;
            const uint32_t stageIdx = commIdx % WORKSPACE_STAGES;
            scheduler.LocalSegment(seq, previews);
            auto syncCommFinish = preview ? headFinish + seq * ForwardResident::PreviewPitch : allFinish;
            auto const& gmSymmetric = gmSymmetricList[resident.Enabled() ? 0U : commIdx % params.dataSlots];
            uint32_t completionPeerIdx = 0;
            int32_t completedBlocks = 0;
            bool completionUsesStriped = false;

            // 预计本轮过后，当前 rank 将累计收到多少 token
            if (!preview && (isRootCore || !scheduler.whole)) {
                receiveAccum += scheduler.GetActualReceiveAccum(commIdx);
            } else if (isRootCore && seq == 0) {
                // On the verified canonical path every local source sends
                // one nonempty slice per wave. Subtract the width ONCE from
                // the original main counter, not once per preview segment.
                const uint32_t begin = rankIdx / params.ranksPerNode * params.ranksPerNode;
                for (uint32_t p = begin; p < begin + params.ranksPerNode; ++p) {
                    headBlocks += scheduler.HeadCount(p);
                }
            }
            auto remapperSrc = scheduler.GetRemapperSrc(commIdx);
            // 等待上一个计算轮次所有 aicore 的计算完成
            if (commIdx >= lead.firstWait) {
                Catlass::Arch::CrossCoreWaitFlag(flagAicFinishStore[(commIdx - lag) % WORKSPACE_STAGES]);
                Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
            }
#ifdef ENABLE_TIMER
            timer.Tik(AscendTimer::AIV);
#endif
            // 选择唯一的 aicore，将当前 rank 的 syncMmadFinish 设置为 commIdx + 1，表示上一个通信轮次计算任务已完成
            if (isRootCore && (seq == 0 || commIdx != 0)) {
                aclshmemx_signal_op(syncMmadFinish, commIdx + 1, ACLSHMEM_SIGNAL_SET, rankIdx);
            }

            if constexpr (EXPORT_ALLTOALLV) {
                // Pipeline the previous stage's ordinary-GM export with the
                // current stage's communication. Both consumers only read the
                // staging buffers, and the per-loop barrier below guarantees
                // that export(i - 1) finishes before its stage can be reused.
                if (commIdx > 0 && isExportWorker) {
                    uint32_t exportIdx = commIdx - 1;
                    uint32_t exportStageIdx = exportIdx % WORKSPACE_STAGES;
                    ExportCurrentStage(params, exportIdx, commShapeM, gmSymmetricList[exportStageIdx],
                                       layoutTagSymmetric, exportPipeline.GetBlockExport());
                }
            }

            if constexpr (USE_UDMA_PEER_SERIAL_SCHEDULE) {
                if constexpr (!USE_GM_SCHEDULER) {
                    // A UDMA queue is owned by one AIV subcore for each destination PE.
                    // Sharing a PE and sync-id between many AIV cores can corrupt or
                    // drop requests. The regular variant keeps local MTE on subcore 0
                    // and remote UDMA puts on subcore 1; the export variant reserves
                    // subcore 0 for the preceding stage's export.
                    bool isPrimaryPeerCore = aicoreIdx < rankSize;
                    bool isExtraSelfCopyCore = aicoreIdx >= rankSize && aicoreIdx < rankSize + selfCopyCores - 1;
                    if (isPrimaryPeerCore || isExtraSelfCopyCore) {
                        uint32_t dstRankIdx = isExtraSelfCopyCore ? rankIdx : aicoreIdx;
                        bool isLocalCopy = dstRankIdx == rankIdx;
                        uint32_t selfWorkerIdx = isExtraSelfCopyCore ? aicoreIdx - rankSize + 1 : 0;
                        bool ownsPeer;
                        if constexpr (EXPORT_ALLTOALLV) {
                            // Subcore 0 is dedicated to export. Subcore 1 owns both
                            // the self MTE copy and remote UDMA submission so the
                            // complete next communication round overlaps export.
                            ownsPeer = subcoreIdx == 1 && (!isLocalCopy || selfWorkerIdx < selfCopyCores);
                        } else {
                            ownsPeer = (isLocalCopy && subcoreIdx == 0 && selfWorkerIdx < selfCopyCores) ||
                                       (!isLocalCopy && isPrimaryPeerCore && subcoreIdx == 1);
                        }
                        if (ownsPeer) {
                            auto commOffset = scheduler.GetBlockOffset(0, dstRankIdx);
                            auto actualCommShape = remapperSrc.GetResidueShape(commOffset);
                            if (Numel(actualCommShape) != 0) {
                                // Uneven AllToAllV routes can give ranks different communication-loop counts.
                                // Wait only when this loop has payload for the destination peer.
                                auto remoteSyncMmadFinish =
                                    static_cast<__gm__ int32_t*>(shmem_ptr(syncMmadFinish, dstRankIdx));
                                aclshmem_signal_wait_until(remoteSyncMmadFinish, ACLSHMEM_CMP_EQ, commIdx + 1);

                                if (isLocalCopy) {
                                    // The MTE path stages data through a bounded UB tile, so
                                    // retain the regular communication-block granularity.
                                    for (uint32_t blockIdx = selfWorkerIdx; blockIdx < scheduler.GetBlockCount();
                                         blockIdx += selfCopyCores) {
                                        auto blockOffset = scheduler.GetBlockOffset(blockIdx, dstRankIdx);
                                        auto blockOffsetSrc = remapperSrc(blockOffset);
                                        auto blockOffsetDst = blockOffset.GetLocalCoord();
                                        auto actualBlockShape =
                                            scheduler.RemapActualBlockShape(blockOffset, remapperSrc);
                                        if (Numel(actualBlockShape) == 0) {
                                            continue;
                                        }

                                        auto gmBlockSrc = gmA[layoutA.GetOffset(blockOffsetSrc)];
                                        auto gmBlockDst = gmSymmetric[layoutTagSymmetric.GetOffset(blockOffsetDst)];
                                        auto layoutBlockSrc = layoutA.GetTileLayout(actualBlockShape);
                                        auto layoutBlockDst = layoutTagSymmetric.GetTileLayout(actualBlockShape);

                                        blockRemoteCopy(gmBlockSrc, layoutBlockSrc, gmBlockDst, layoutBlockDst,
                                                        actualBlockShape, dstRankIdx);
                                    }
                                    // All self-copy workers are joined by the
                                    // loop-end hardware barrier. Keep a single
                                    // SHMEM signal owner for the local PE; the
                                    // leader publishes the scheduler's complete
                                    // block count while the barrier protects data
                                    // visibility before AIC is released.
                                    if (selfWorkerIdx == 0) {
                                        auto peerCompletedBlocks =
                                            static_cast<int32_t>(Numel(CeilDiv(actualCommShape, blockShape)));
                                        if constexpr (EXPORT_ALLTOALLV) {
                                            completedBlocks = peerCompletedBlocks;
                                        } else {
                                            // This worker owns only a self MTE copy.
                                            aclshmemx_mte_quiet();
                                            aclshmemx_signal_op(syncCommFinish, peerCompletedBlocks,
                                                                ACLSHMEM_SIGNAL_ADD, dstRankIdx);
                                        }
                                    }
                                } else {
                                    // UDMA does not need the MTE communication block. Submit
                                    // the whole contiguous slice once, matching the proven
                                    // Ascend950 UDMA AllGather schedule. Besides reducing WQE
                                    // pressure, quiet now observes the complete peer slice.
                                    auto commOffsetSrc = remapperSrc(commOffset);
                                    auto commOffsetDst = commOffset.GetLocalCoord();
                                    auto gmCommSrc = gmA[layoutA.GetOffset(commOffsetSrc)];
                                    auto gmCommDst = gmSymmetric[layoutTagSymmetric.GetOffset(commOffsetDst)];
                                    auto layoutCommSrc = layoutA.GetTileLayout(actualCommShape);
                                    auto layoutCommDst = layoutTagSymmetric.GetTileLayout(actualCommShape);

                                    blockRemoteCopy(gmCommSrc, layoutCommSrc, gmCommDst, layoutCommDst, actualCommShape,
                                                    dstRankIdx);
                                    auto peerCompletedBlocks =
                                        static_cast<int32_t>(Numel(CeilDiv(actualCommShape, blockShape)));
                                    if constexpr (EXPORT_ALLTOALLV) {
                                        completedBlocks = peerCompletedBlocks;
                                    } else {
                                        blockRemoteCopy.CompleteForSignal();
                                        aclshmemx_signal_op(syncCommFinish, peerCompletedBlocks, ACLSHMEM_SIGNAL_ADD,
                                                            dstRankIdx);
                                    }
                                }
                                completionPeerIdx = dstRankIdx;
                            }
                        }
                    }
                } else {
                    // A UDMA queue is owned by one AIV subcore for each destination PE.
                    // A core visits multiple peers when EP exceeds the core count.
                    // Sharing a PE and sync-id between many AIV cores can corrupt or
                    // drop requests. The regular variant keeps local MTE on subcore 0
                    // and remote UDMA puts on subcore 1; the export variant reserves
                    // subcore 0 for the preceding stage's export.
                    MoePeerSchedule peerSchedule{rankSize, rankIdx, coreCount, aicoreIdx, selfCopyCores};
                    bool isPrimaryPeerCore = peerSchedule.isPrimaryPeerCore;
                    bool isExtraSelfCopyCore = peerSchedule.isExtraSelfCopyCore;
                    ForwardAbLane lane{rankSize, rankIdx, coreCount, aicoreIdx, subcoreIdx,
                        params.ranksPerNode, split, peerSchedule.firstPeer, peerSchedule.peerStride};
                    lane.SpreadCrossNode(coreCount, aicoreIdx, ForwardGPolicy::Spread);
                    const uint32_t firstPeer = lane.first;
                    const uint32_t peerStride = lane.stride;
                    int32_t pendingBlocks = 0;
                    uint32_t pendingPeer = rankSize;
                    const bool pairRound = !EXPORT_ALLTOALLV && params.ranksPerNode != 0;
                    const bool worker = split || isPrimaryPeerCore || isExtraSelfCopyCore;
                    const bool runLane = !(early && commIdx == 0) || (preview == lane.local);
                    for (uint32_t pos = firstPeer; worker && runLane && pos < rankSize; pos += peerStride) {
                        const uint32_t dstRankIdx = lane.Peer(pos);
                        bool isLocalCopy = dstRankIdx == rankIdx;
                        uint32_t selfWorkerIdx = split ? 0 : peerSchedule.selfWorkerIdx;
                        bool ownsPeer;
                        if constexpr (EXPORT_ALLTOALLV) {
                            // Subcore 0 is dedicated to export. Subcore 1 owns both
                            // the self MTE copy and remote UDMA submission so the
                            // complete next communication round overlaps export.
                            ownsPeer = subcoreIdx == 1 && (!isLocalCopy || selfWorkerIdx < selfCopyCores);
                        } else {
                            ownsPeer = split || (isLocalCopy && subcoreIdx == 0 && selfWorkerIdx < selfCopyCores) ||
                                       (!isLocalCopy && isPrimaryPeerCore && subcoreIdx == 1);
                        }
                        if (ownsPeer) {
                            auto commOffset = scheduler.GetBlockOffset(0, dstRankIdx);
                            auto actualCommShape = remapperSrc.GetResidueShape(commOffset);
                            if (Numel(actualCommShape) != 0) {
                                // Empty peers may have completed fewer communication rounds.
                                auto remoteSyncMmadFinish =
                                    static_cast<__gm__ int32_t*>(shmem_ptr(syncMmadFinish, dstRankIdx));
                                if (pendingBlocks == 0) {
                                    aclshmem_signal_wait_until(remoteSyncMmadFinish, ACLSHMEM_CMP_EQ, commIdx + 1);
                                }

                                if (isLocalCopy) {
                                    // The MTE path stages data through a bounded UB tile, so
                                    // retain the regular communication-block granularity.
                                    for (uint32_t blockIdx = selfWorkerIdx; blockIdx < scheduler.GetBlockCount();
                                         blockIdx += selfCopyCores) {
                                        auto blockOffset = scheduler.GetBlockOffset(blockIdx, dstRankIdx);
                                        auto blockOffsetSrc = remapperSrc(blockOffset);
                                        auto blockOffsetDst = blockOffset.GetLocalCoord();
                                        auto actualBlockShape =
                                            scheduler.RemapActualBlockShape(blockOffset, remapperSrc);
                                        if (Numel(actualBlockShape) == 0) {
                                            continue;
                                        }

                                        auto gmBlockSrc = gmA[layoutA.GetOffset(blockOffsetSrc)];
                                        auto gmBlockDst = gmSymmetric[resident.Enabled()
                                            ? (uint64_t(scheduler.ResidentAddress(dstRankIdx, commIdx)) +
                                               MatrixCoord(blockOffset.GetMatrixCoord()).row()) * params.problemShape.k() +
                                               MatrixCoord(blockOffset.GetMatrixCoord()).column()
                                            : layoutTagSymmetric.GetOffset(blockOffsetDst)];
                                        auto layoutBlockSrc = layoutA.GetTileLayout(actualBlockShape);
                                        auto layoutBlockDst = layoutTagSymmetric.GetTileLayout(actualBlockShape);

                                        blockRemoteCopy(gmBlockSrc, layoutBlockSrc, gmBlockDst, layoutBlockDst,
                                                        actualBlockShape, dstRankIdx);
                                    }
                                    // All self-copy workers are joined by the
                                    // loop-end hardware barrier. Keep a single
                                    // SHMEM signal owner for the local PE; the
                                    // leader publishes the scheduler's complete
                                    // block count while the barrier protects data
                                    // visibility before AIC is released.
                                    if (selfWorkerIdx == 0) {
                                        auto peerCompletedBlocks =
                                            static_cast<int32_t>(scheduler.CompletionCount(actualCommShape));
                                        if constexpr (EXPORT_ALLTOALLV) {
                                            completedBlocks = peerCompletedBlocks;
                                        } else {
                                            // This worker owns only a self MTE copy.
                                            aclshmemx_mte_quiet();
                                            aclshmemx_signal_op(syncCommFinish, peerCompletedBlocks,
                                                                ACLSHMEM_SIGNAL_ADD, dstRankIdx);
                                        }
                                    }
                                } else {
                                    // UDMA does not need the MTE communication block. Submit
                                    // the whole contiguous slice once, matching the proven
                                    // Ascend950 UDMA AllGather schedule. Besides reducing WQE
                                    // pressure, quiet now observes the complete peer slice.
                                    auto commOffsetSrc = remapperSrc(commOffset);
                                    auto commOffsetDst = commOffset.GetLocalCoord();
                                    auto gmCommSrc = gmA[layoutA.GetOffset(commOffsetSrc)];
                                    auto gmCommDst = gmSymmetric[resident.Enabled()
                                        ? uint64_t(scheduler.ResidentAddress(dstRankIdx, commIdx)) * params.problemShape.k()
                                        : layoutTagSymmetric.GetOffset(commOffsetDst)];
                                    auto layoutCommSrc = layoutA.GetTileLayout(actualCommShape);
                                    auto layoutCommDst = layoutTagSymmetric.GetTileLayout(actualCommShape);

                                    const uint32_t columns = actualCommShape.column();
                                    const bool localPreviewPair =
                                        !EXPORT_ALLTOALLV && preview && previews > 1U && split && lane.local &&
                                        params.ranksPerNode > 1U && rankSize > params.ranksPerNode &&
                                        dstRankIdx != rankIdx && resident.Local(rankIdx, dstRankIdx) &&
                                        actualCommShape.row() >= 2U && columns != 0U &&
                                        uint64_t(actualCommShape.row()) * columns * sizeof(ElementA) <= 0xffffffffULL;
                                    const bool striped =
                                        (localPreviewPair ||
                                         Comm::Tile::UseStripedPeer(rankIdx, dstRankIdx, params.ranksPerNode)) &&
                                        layoutCommSrc.stride(0) == columns && layoutCommDst.stride(0) == columns;
                                    if (prepostedPeer == dstRankIdx) {
                                        prepostedPeer = rankSize;
                                    } else if (prepostedSecond == dstRankIdx) {
                                        prepostedSecond = rankSize;
                                    } else {
                                        if (striped) {
                                            auto* dst = reinterpret_cast<__gm__ uint8_t*>(
                                                const_cast<__gm__ ElementA*>(gmCommDst.GetPhyAddr()));
                                            auto* src = reinterpret_cast<__gm__ uint8_t*>(
                                                const_cast<__gm__ ElementA*>(gmCommSrc.GetPhyAddr()));
                                            if (localPreviewPair) {
                                                PutLocalPreview(dst, src, actualCommShape.row(),
                                                                columns * sizeof(ElementA), dstRankIdx);
                                            } else {
                                                Comm::Tile::StripedPutRows(dst, src, actualCommShape.row(),
                                                                       columns * sizeof(ElementA), dstRankIdx);
                                            }
                                        } else {
                                            blockRemoteCopy(gmCommSrc, layoutCommSrc, gmCommDst, layoutCommDst,
                                                            actualCommShape, dstRankIdx);
                                        }
                                    }
                                    auto peerCompletedBlocks =
                                        static_cast<int32_t>(scheduler.CompletionCount(actualCommShape));
                                    if constexpr (EXPORT_ALLTOALLV) {
                                        completedBlocks = peerCompletedBlocks;
                                        completionUsesStriped = striped;
                                    } else {
                                        // At most two credited cross-node peers are outstanding.
                                        // Probe only the immediately following owned peer. GE 0
                                        // is non-blocking after the startup reset/barrier; never
                                        // wait for a new credit while owing a completion signal.
                                        if (pairRound && pendingBlocks == 0 && striped && !localPreviewPair) {
                                            const uint32_t next = lane.Peer(pos + peerStride);
                                            if (next < rankSize &&
                                                Comm::Tile::UseStripedPeer(rankIdx, next, params.ranksPerNode)) {
                                                const auto off = scheduler.GetBlockOffset(0, next);
                                                const auto shape = remapperSrc.GetResidueShape(off);
                                                if (Numel(shape) != 0 &&
                                                    layoutA.GetTileLayout(shape).stride(0) == shape.column() &&
                                                    layoutTagSymmetric.GetTileLayout(shape).stride(0) == shape.column()) {
                                                    auto* credit = static_cast<__gm__ int32_t*>(
                                                        shmem_ptr(syncMmadFinish, next));
                                                    if (aclshmem_signal_wait_until(credit, ACLSHMEM_CMP_GE, 0) ==
                                                        static_cast<int32_t>(commIdx + 1)) {
                                                        pendingPeer = dstRankIdx;
                                                        pendingBlocks = peerCompletedBlocks;
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                        if (pendingBlocks != 0) {
                                            Comm::Tile::FinishStripedPeer(pendingPeer);
                                            aclshmemx_signal_op(syncCommFinish, pendingBlocks,
                                                                ACLSHMEM_SIGNAL_ADD, pendingPeer);
                                            pendingBlocks = 0;
                                            if (ForwardGPolicy::TailPost && !preview) {
                                                TryForwardPost(params, scheduler, lane, pos, commIdx + 1,
                                                    gmA, gmSymmetricList, layoutTagSymmetric, prepostedPeer, prepostedSecond);
                                            }
                                        }
                                        if (striped) {
                                            Comm::Tile::FinishStripedPeer(dstRankIdx);
                                        } else {
                                            blockRemoteCopy.CompleteForSignal();
                                        }
                                        aclshmemx_signal_op(syncCommFinish, peerCompletedBlocks, ACLSHMEM_SIGNAL_ADD,
                                                            dstRankIdx);
                                    }
                                }
                                completionPeerIdx = dstRankIdx;
                            }
                        }
                        if constexpr (EXPORT_ALLTOALLV) {
                            // A completion counter belongs to one peer. Drain and
                            // signal before this worker proceeds to its next peer;
                            // the final peer retains the existing loop-end drain.
                            if (completedBlocks > 0 && dstRankIdx + peerStride < rankSize) {
                                Comm::Tile::CompleteExportPeer(blockRemoteCopy, completionPeerIdx,
                                                               completionUsesStriped, false);
                                aclshmemx_signal_op(syncCommFinish, completedBlocks, ACLSHMEM_SIGNAL_ADD,
                                                    completionPeerIdx);
                                completedBlocks = 0;
                                completionUsesStriped = false;
                            }
                        }
                    }
                    if constexpr (!EXPORT_ALLTOALLV) {
                        // Two private entries also cover a partially filled pair.
                        // Recheck after the last current-round notification. A failed
                        // probe simply leaves the regular credit + PUT path intact.
                        const uint32_t targetRound = preview ? 0 : commIdx + 1;
                        const bool canPost = preview || (commIdx == 0 && (firstRows < commShapeM || scheduler.whole)) ||
                            (params.ranksPerNode && (params.dataSlots > WORKSPACE_STAGES ||
                                                     (scheduler.whole && ForwardGPolicy::TailPost)));
                        if (canPost && (!preview || !seq) && targetRound < commLoops && worker &&
                            (subcoreIdx == 1 || (split && !lane.local))) {
                            TryForwardPost(params, scheduler, lane, rankSize, targetRound,
                                gmA, gmSymmetricList, layoutTagSymmetric, prepostedPeer, prepostedSecond);
                        }
                    }
                }

                // UDMA puts are non-blocking. Publish completion only after
                // quiet has drained this worker's queue; a fence alone does
                // not make the remote stage consumable by the export path.
                if constexpr (EXPORT_ALLTOALLV) {
                    if (isCommWorker) {
                        Comm::Tile::CompleteExportPeer(blockRemoteCopy, completionPeerIdx,
                                                       completionUsesStriped, true);
                    }
                    if (completedBlocks > 0) {
                        aclshmemx_signal_op(syncCommFinish, completedBlocks, ACLSHMEM_SIGNAL_ADD, completionPeerIdx);
                    }
                    if (isCommWorker && commIdx + 1 < commLoops) {
                        blockRemoteCopy.InitBlockLoop();
                    }
                }
            } else {
                for (auto iter = scheduler.Begin(commIdx); !iter.End(); iter.Next()) {
                    auto blockOffset = scheduler.GetBlockOffset(iter);

                    auto blockOffsetSrc = remapperSrc(blockOffset);
                    auto blockOffsetDst = blockOffset.GetLocalCoord();
                    auto actualBlockShape = scheduler.RemapActualBlockShape(blockOffset, remapperSrc);
                    if (Numel(actualBlockShape) == 0) {
                        continue;
                    }

                    auto gmBlockSrc = gmA[layoutA.GetOffset(blockOffsetSrc)];
                    auto gmBlockDst = gmSymmetric[layoutTagSymmetric.GetOffset(blockOffsetDst)];

                    auto layoutBlockSrc = layoutA.GetTileLayout(actualBlockShape);
                    auto layoutBlockDst = layoutTagSymmetric.GetTileLayout(actualBlockShape);

                    auto dstRankIdx = blockOffset.remote();
                    auto remoteSyncMmadFinish = static_cast<__gm__ int32_t*>(shmem_ptr(syncMmadFinish, dstRankIdx));
                    aclshmem_signal_wait_until(remoteSyncMmadFinish, ACLSHMEM_CMP_EQ, commIdx + 1);
                    blockRemoteCopy(gmBlockSrc, layoutBlockSrc, gmBlockDst, layoutBlockDst, actualBlockShape,
                                    dstRankIdx);

                    blockRemoteCopy.CompleteForSignal();
                    aclshmemx_signal_op(syncCommFinish, 1, ACLSHMEM_SIGNAL_ADD, dstRankIdx);
                }
            }

            // 等待当前 commIdx 下，所有写到当前 rank symmetric 上的数据都写完
            if (isRootCore) {
                const uint32_t expected = preview ? headBlocks : receiveAccum - headBlocks;
                aclshmem_signal_wait_until(syncCommFinish, ACLSHMEM_CMP_EQ, expected);
            }
            // 等待当前通信轮次下数据接收完成后，所有的 aic 通知 aiv 开始计算本轮的
            if constexpr (EXPORT_ALLTOALLV) {
                // Export reads stage(i - 1), so it does not depend on the
                // current receive-counter wait. The single loop-end barrier
                // joins export and communication workers and also guarantees
                // that every self-copy slice is visible before AIC is released.
                if (isExportWorker) {
                    if (commIdx > 0) {
                        exportPipeline.FinalizeBlockLoop();
                        exportPipeline.InitBlockLoop();
                    }
                }
                Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
            } else {
                Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
            }
#ifdef ENABLE_TIMER
            timer.Tok<Overwrite>(AscendTimer::AIV);
#endif
            Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishComm[preview ? LOCAL_FLAG : stageIdx]);
        }
        if constexpr (EXPORT_ALLTOALLV) {
            // Drain the final stage; there is no communication(i + 1) with
            // which to overlap it. AIC can still compute the same stage in
            // parallel because both operations are read-only on staging GM.
            if (isExportWorker) {
                if (commLoops > 0) {
                    uint32_t exportIdx = commLoops - 1;
                    uint32_t exportStageIdx = exportIdx % WORKSPACE_STAGES;
                    ExportCurrentStage(params, exportIdx, commShapeM, gmSymmetricList[exportStageIdx],
                                       layoutTagSymmetric, exportPipeline.GetBlockExport());
                }
                exportPipeline.FinalizeBlockLoop();
            }
            Catlass::Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        } else {
            blockRemoteCopy.FinalizeBlockLoop();
        }
    }

private:

    // Two contiguous requests on the same local peer's private SQ pair.
    // Only a non-export segmented preview can enter here. The existing
    // FinishStripedPeer drains both queues before the single completion ADD.
    CATLASS_DEVICE static void PutLocalPreview(__gm__ uint8_t* dst, __gm__ uint8_t* src,
                                                uint32_t rows, uint32_t rowBytes, uint32_t peer)
    {

        const uint32_t lower = rows / 2U;
        const uint32_t first = (rows - lower) * rowBytes;
        const uint32_t second = lower * rowBytes;
        auto scratch = static_cast<__ubuf__ uint8_t*>(nullptr);

        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(dst, src, scratch, first, peer, 0, 0);

        aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S>(dst + first, src + first, scratch, second, peer, 1, 0);

    }


    struct ForwardLead {
        uint32_t distance, firstWait;
    };

    CATLASS_HOST_DEVICE static ForwardLead MakeForwardLead(const ForwardResident& r,
        uint32_t slots, uint32_t flags, uint32_t previews)
    {
        const uint32_t base = r.Lag(flags);
        // Multiple previews require the validated narrow, resident, single
        // expert route. Never adjust a ring that can reuse physical data.
        if (previews <= 1U || !r.Full() || !r.Closed() || r.batch != 1U || slots < 2U)
            return {base, base};
        const uint32_t target = (slots + 1U) / 2U;
        const uint32_t limit = target < 2U ? 2U : target;
        const uint32_t distance = limit < base ? limit : base;
        // Leave the original warm section untouched. Never increase
        // the maximum number of consecutive, unconsumed stage flags.
        const uint32_t warm = r.head < base ? r.head : base;
        return {distance, warm > distance ? warm : distance};
    }

    // Reserve a prefix of the next nonempty sends. A blocked peer ends the
    // prefix: skipping it could leave two posts outstanding when its regular
    // PUT starts. No notification is sent before the matching real round.
    template <class StageLayout>
    CATLASS_DEVICE static void TryForwardPost(Params const& params,
        BlockCommScheduler& scheduler, const ForwardAbLane& lane, uint32_t limit, uint32_t target,
        AscendC::GlobalTensor<ElementA>& gmA, AscendC::GlobalTensor<ElementA>* slots,
        const StageLayout& layout, uint32_t& posted, uint32_t& second)
    {
        const uint32_t ranks = params.problemShape.rankSize();
        if (target >= scheduler.GetCommLoops() || (posted != ranks && second != ranks)) return;
        const bool paired = limit < ranks;
        if (paired) {
            // The first completion has been signalled. The second still
            // occupies one entry. Admit a single future PUT only after
            // ruling out any later work in this round (including sparse
            // lanes). Never prepost to the still busy peer at limit.
            if (!ForwardGPolicy::TailPost || !target || posted != ranks || second != ranks) return;
            auto current = scheduler.GetRemapperSrc(target - 1);
            for (uint32_t i = limit + lane.stride; i < ranks; i += lane.stride) {
                const auto off = scheduler.GetBlockOffset(0, lane.Peer(i));
                if (Numel(current.GetResidueShape(off))) return;
            }
        }
        auto remap = scheduler.GetRemapperSrc(target);
        const uint32_t threshold = params.resident.PostCredit(target, params.dataSlots, WORKSPACE_STAGES);
        for (uint32_t pos = lane.first; pos < limit; pos += lane.stride) {
            const uint32_t peer = lane.Peer(pos);
            if (peer == posted || peer == second) continue;
            const auto off = scheduler.GetBlockOffset(0, peer);
            const auto shape = remap.GetResidueShape(off);
            if (Numel(shape) == 0) continue;
            if (!Comm::Tile::UseStripedPeer(params.problemShape.rankIdx(), peer, params.ranksPerNode) ||
                params.layoutTagA.GetTileLayout(shape).stride(0) != shape.column() ||
                layout.GetTileLayout(shape).stride(0) != shape.column()) return;
            if (threshold) {
                auto* credit = static_cast<__gm__ int32_t*>(shmem_ptr(
                    reinterpret_cast<__gm__ int32_t*>(params.syncMmadFinish), peer));
                // GE 0 observes without blocking on the future credit.
                if (aclshmem_signal_wait_until(credit, ACLSHMEM_CMP_GE, 0) < static_cast<int32_t>(threshold)) return;
            }
            auto tensorA = gmA[params.layoutTagA.GetOffset(remap(off))];
            auto tensorD = slots[params.resident.Enabled() ? 0U : target % params.dataSlots][
                params.resident.Enabled() ? uint64_t(scheduler.ResidentAddress(peer, target)) * shape.column()
                                          : layout.GetOffset(off.GetLocalCoord())];
            auto* dst = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ ElementA*>(tensorD.GetPhyAddr()));
            auto* src = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ ElementA*>(tensorA.GetPhyAddr()));
            Comm::Tile::StripedPutRows(dst, src, shape.row(), shape.column() * sizeof(ElementA), peer);
            if (posted == ranks) posted = peer;
            else second = peer;
            if (paired || (posted != ranks && second != ranks)) return;
        }
    }

    template <class ExportCopy>
    CATLASS_DEVICE void ExportCurrentStage(Params const& params, uint32_t commIdx, uint32_t commShapeM,
                                           AscendC::GlobalTensor<ElementA> const& gmSymmetric,
                                           layout::DistRowMajor const& layoutTagSymmetric, ExportCopy& blockExport)
    {
        static_assert(EXPORT_ALLTOALLV, "AllToAllV export is only available in the export kernel variant");

        AscendC::GlobalTensor<ElementA> gmOutput;
        gmOutput.SetGlobalBuffer(params.ptrAllToAllVOutput);
        Catlass::layout::RowMajor layoutOutput{tla::get<0>(params.layoutC.shape()), params.problemShape.k()};

        auto blockShape = params.blockCommParams.BlockShape();
        uint32_t aivSubcoreCount = AscendC::GetSubBlockNum();
        uint32_t coreIdx = AscendC::GetBlockIdx() / aivSubcoreCount;
        // GetBlockNum() is already the number of physical AI cores for this
        // mixed AIC/AIV launch; only GetBlockIdx() contains the subcore index.
        uint32_t coreCount = AscendC::GetBlockNum();
        uint32_t exportCoreCount = params.exportCoreCount == 0 ? coreCount : Min(params.exportCoreCount, coreCount);
        if (AscendC::GetSubBlockIdx() != 0 || coreCount == 0 || coreIdx >= exportCoreCount) {
            return;
        }

        uint64_t sourceOffsets[BlockMmadScheduler::MoeConstraints::RANK_SIZE_LIMIT]{0};
        bool useRouteMetadata = params.routeMetadata != nullptr;
        if constexpr (USE_GM_SCHEDULER) {
            useRouteMetadata = params.problemShape.rankSize() <= MOE_ROUTE_MAX_RANKS && useRouteMetadata;
        }
        uint64_t outputOffset = 0;
        uint64_t windowStart = static_cast<uint64_t>(commIdx) * commShapeM;
        uint64_t windowEnd = windowStart + commShapeM;
        uint32_t taskIdx = 0;
        for (uint32_t localExpertIdx = 0; localExpertIdx < params.problemShape.localExpertNum(); ++localExpertIdx) {
            for (uint32_t srcRankIdx = 0; srcRankIdx < params.problemShape.rankSize(); ++srcRankIdx) {
                uint64_t sourceOffset = sourceOffsets[srcRankIdx];
                uint64_t tokenCount = params.problemShape.globalTokensPerLocalExpert(srcRankIdx, localExpertIdx);
                uint64_t segmentOutputOffset = outputOffset;
                if (useRouteMetadata) {
                    uint32_t segmentIdx = localExpertIdx * params.problemShape.rankSize() + srcRankIdx;
                    sourceOffset = params.routeMetadata->segments[segmentIdx].sourceRowOffset;
                    tokenCount = params.routeMetadata->segments[segmentIdx].rows;
                    segmentOutputOffset = params.routeMetadata->segments[segmentIdx].outputRowOffset;
                }
                uint64_t copyBegin = Max(sourceOffset, windowStart);
                uint64_t copyEnd = Min(sourceOffset + tokenCount, windowEnd);
                copyEnd = Max(copyBegin, copyEnd);
                uint32_t rows = static_cast<uint32_t>(copyEnd - copyBegin);
                uint64_t stageTokenOffset = copyBegin - windowStart;
                uint64_t outputTokenOffset = segmentOutputOffset + copyBegin - sourceOffset;
                MatrixCoord segmentShape{rows, params.problemShape.k()};
                MatrixCoord blockGrid = CeilDiv(segmentShape, blockShape);
                uint32_t segmentTasks = Numel(blockGrid);
                for (uint32_t segmentTask = 0; segmentTask < segmentTasks; ++segmentTask, ++taskIdx) {
                    if (taskIdx % exportCoreCount != coreIdx) {
                        continue;
                    }
                    MatrixCoord blockCoord{segmentTask / blockGrid.column(), segmentTask % blockGrid.column()};
                    MatrixCoord blockOffset = blockCoord * blockShape;
                    MatrixCoord actualBlockShape = Min(blockShape, ClipSub(segmentShape, blockOffset));

                    DistMatrixCoord srcOffset{static_cast<uint32_t>(stageTokenOffset) + blockOffset.row(),
                                              blockOffset.column(), srcRankIdx};
                    MatrixCoord dstOffset{static_cast<uint32_t>(outputTokenOffset) + blockOffset.row(),
                                          blockOffset.column()};

                    auto gmSrc = gmSymmetric[layoutTagSymmetric.GetOffset(srcOffset)];
                    auto gmDst = gmOutput[layoutOutput.GetOffset(dstOffset)];
                    auto layoutSrc = layoutTagSymmetric.GetTileLayout(actualBlockShape);
                    auto layoutDst = layoutOutput.GetTileLayout(actualBlockShape);
                    blockExport(gmSrc, layoutSrc, gmDst, layoutDst, actualBlockShape);
                }
                if (!useRouteMetadata) {
                    sourceOffsets[srcRankIdx] += tokenCount;
                    outputOffset += tokenCount;
                }
            }
        }
    }

    Catlass::Arch::CrossCoreFlag flagAicFinishStore[WORKSPACE_STAGES];
    Catlass::Arch::CrossCoreFlag flagAivFinishComm[WORKSPACE_STAGES + (AB_FORWARD ? 1 : 0)];
    Catlass::Arch::Resource<ArchTag> resource;
#ifdef ENABLE_TIMER
    AscendTimerDevice timer;
#endif
};

}  // namespace Catccos::DGemm::Kernel

#endif
