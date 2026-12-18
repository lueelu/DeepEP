/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#pragma once
#if defined(DEEPEP_EP_GMM_V3)
#include "large_ep_pipeline_kernel.hpp"
#include "canonical_reverse_plan.hpp"

namespace deepep::ep_gmm_fused::LargeEpPipeline {

template <class Config>
class CanonicalReverseKernel {
    using Plan = CanonicalReversePlan;
    static constexpr uint32_t kPeers = LanePlan::kUsualCursorSlots;
    using Block = typename Kernel<Config, TilingValidation::kMaxRanks, kPeers>::Block;
    static_assert(Config::kWorkspaceStages == Plan::kSlots && SignalLayout::kStages == Plan::kSlots);
    static_assert(Plan::kCores <= SignalLayout::kInlineCores);
    static_assert((128U - 2) / (Plan::kCores - 1) + 1 <= kPeers);
    static_assert(Config::kN0 == 256 && Config::kK0 == 256);

public:
    using Params = LargeEpParams<Config>;
    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(const Params& pipeline)
    {
        const Plan plan(pipeline.base.problemShape.rankSize());
        if constexpr (CORE_TYPE == AscendC::AIC)
            RunAic(pipeline, plan);
        else
            RunAiv(pipeline, plan);
    }

private:
    CATLASS_DEVICE void RunAic(const Params& pipeline, const Plan& plan)
    {
        const auto& params = pipeline.base;
        const uint32_t rank = params.problemShape.rankIdx();
        const uint32_t k = params.problemShape.k();
        constexpr uint32_t n = Plan::kColumns;
        constexpr uint32_t nTiles = n / Config::kN0;
        // A block can start on the last row of a peer and extend over the next peers.
        constexpr uint32_t maxSegments = 1 + (Config::kM0 - 1 + Plan::kWidth - 1) / Plan::kWidth;
        AscendC::GlobalTensor<bfloat16_t> a, b;
        a.SetGlobalBuffer(params.ptrA);
        b.SetGlobalBuffer(params.ptrB);
        auto tensorA = tla::MakeTensor(a, params.layoutA, Catlass::Arch::PositionGM{});
        uint32_t task = AscendC::GetBlockIdx();
        for (uint32_t r = 0; r < plan.rounds; ++r) {
            const uint32_t slot = r % Plan::kSlots;
            if (r >= Plan::kSlots) SyncState::WaitReleased(slot);
            auto stage = reinterpret_cast<__gm__ bfloat16_t*>(params.ptrSymmetric) + plan.StageRow(r, 0) * n;
            Catlass::Arch::Resource<Catlass::Arch::Ascend950> resource;
            Block block(resource);
            auto tensorB = tla::MakeTensor(b[static_cast<uint64_t>(r) * k * n], params.layoutB,
                                           Catlass::Arch::PositionGM{});
            const uint32_t width = plan.Width(rank, r);
            const CanonicalReverseTiles<Config::kM0> tiles(plan.ranks * width);
            const bool split = r + 1 == plan.rounds;
            const bool descending = split && (rank & 1U);
            const uint32_t first = split ? tiles.FirstBlocks(descending) : tiles.blocks;
            // One expert per round. Even an empty band must publish from every AIC.
            if (plan.Chunk(r) != 0) SyncState::PublishChunk(slot);
            for (uint32_t pass = 0; pass < (split ? 2U : 1U); ++pass) {
                const uint32_t stop = (pass == 0 ? first : tiles.blocks) * nTiles;
                for (; task < stop; task += Plan::kCores) {
                    const uint32_t mBlock = descending ? tiles.blocks - 1 - task / nTiles : task / nTiles;
                    const uint32_t row = tiles.Row(mBlock);
                    const uint32_t end = tiles.Row(mBlock + 1);
                    const uint32_t column = (task % nTiles) * Config::kN0;
                    auto tileA = tla::GetTile(tensorA, tla::MakeCoord(plan.Input(rank, r) + row, 0U),
                                              tla::MakeShape(end - row, k));
                    auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, column),
                                              tla::MakeShape(k, Config::kN0));
                    PeerAggregate::SegmentedOutputFor<maxSegments> output;
                    output.stage = stage;
                    output.columns = n;
                    output.columnOffset = column;
                    output.tileColumns = Config::kN0;
                    Plan::Segment(output, width, row, end);
                    const auto shape = Catlass::GemmCoord{end - row, Config::kN0, k};
                    block(tileA, tileB, output, shape);
                }
                SyncState::PublishChunk(slot);
            }
            task -= tiles.blocks * nTiles;
            if (plan.Chunk(r) == 0) SyncState::PublishChunk(slot);
        }
    }

    CATLASS_DEVICE void RunAiv(const Params& pipeline, const Plan& plan)
    {
        const auto& params = pipeline.base;
        const uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        const uint32_t subcore = AscendC::GetSubBlockIdx();
        const uint32_t rank = params.problemShape.rankIdx();
        const LanePlan lane(plan.ranks, rank, Plan::kCores, core, subcore, params.selfCopyCores);
        SyncState sync(params.syncMmadFinish);
        for (uint32_t slot = 0; slot < Plan::kSlots; ++slot) {
            if (lane.notifier) aclshmemx_signal_op(sync.Core(core, slot), 0, ACLSHMEM_SIGNAL_SET, rank);
            if (lane.coordinator) {
                aclshmemx_signal_op(sync.Ready(slot), 0, ACLSHMEM_SIGNAL_SET, rank);
                aclshmemx_signal_op(sync.Complete(slot), 0, ACLSHMEM_SIGNAL_SET, rank);
            }
        }
        aclshmemx_barrier_all_vec();
        Catlass::Arch::Resource<Catlass::Arch::Ascend950> resource;
        typename Config::BlockComm copy(resource, params.blockCommParams);
        AscendC::GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrC));
        constexpr uint32_t n = Plan::kColumns;
        const auto sourceLayout = Catlass::layout::RowMajor(Plan::kPitch, n);
        const auto& outputLayout = params.layoutTagComm;
        for (uint32_t r = 0; r < plan.rounds; ++r) {
            const uint32_t slot = r % Plan::kSlots;
            const uint32_t publications = plan.Publications(r);
            if (lane.notifier) {
                for (uint32_t p = 0; p < publications; ++p) {
                    SyncState::WaitChunk(slot);
                    aclshmemx_signal_op(sync.Core(core, slot), plan.Sequence(r, p), ACLSHMEM_SIGNAL_SET, rank);
                }
            } else if (lane.coordinator) {
                for (uint32_t p = 0; p < publications; ++p) {
                    const int32_t sequence = plan.Sequence(r, p);
                    for (uint32_t producer = 0; producer < Plan::kCores; ++producer)
                        aclshmem_signal_wait_until(sync.Core(producer, slot), ACLSHMEM_CMP_GE, sequence);
                    aclshmemx_signal_op(sync.Ready(slot), sequence, ACLSHMEM_SIGNAL_SET, rank);
                }
            }
            if (lane.peers != 0) {
                AscendC::GlobalTensor<bfloat16_t> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrSymmetric) +
                                       plan.StageRow(r, rank) * n);
                // Each peer supplies exactly one nonempty contiguous segment per
                // round. Keep ownership, poll order and the original two-QP drain.
                __gm__ int32_t* ready[kPeers];
                uint32_t pending = (1U << lane.peers) - 1;
                uint32_t active = lane.peers;
                for (uint32_t i = 0; i < lane.peers; ++i)
                    ready[i] = static_cast<__gm__ int32_t*>(aclshmem_ptr(sync.Ready(slot), lane.Peer(i)));
                const CompleteTerminalGet complete{sync.Complete(slot)};
                while (active != 0) {
                    TerminalGetPair pair(plan.ranks);
                    for (uint32_t i = 0; i < lane.peers; ++i) {
                        if (!(pending & (1U << i))) continue;
                        const uint32_t peer = lane.Peer(i);
                        const int32_t wanted = plan.Wanted(peer, rank, r);
                        if (aclshmem_signal_wait_until(ready[i], ACLSHMEM_CMP_GE,
                                                      pair.ReadinessTarget(active, wanted)) < wanted) {
                            if (pair.HasPending()) break;
                            continue;
                        }
                        pending &= ~(1U << i);
                        --active;
                        const uint32_t rows = plan.Width(peer, r);
                        auto src = source[0];
                        auto dst = output[outputLayout.GetOffset(Catlass::MatrixCoord{plan.Output(peer, r), 0})];
                        if (Catccos::Comm::Tile::UseStripedPeer(rank, peer, pipeline.ranksPerNode)) {
                            Catccos::Comm::Tile::StripedGetRows(
                                reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ bfloat16_t*>(dst.GetPhyAddr())),
                                reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ bfloat16_t*>(src.GetPhyAddr())),
                                rows, n * sizeof(bfloat16_t), peer);
                            const bool nextCross = (pending & (1U << (i + 1))) &&
                                Catccos::Comm::Tile::UseStripedPeer(rank, lane.Peer(i + 1), pipeline.ranksPerNode);
                            if (!pair.AfterPost(peer, true, nextCross, complete)) complete(peer);
                        } else {
                            const Catlass::MatrixCoord shape{rows, n};
                            copy.InitBlockLoop();
                            copy(src, sourceLayout.GetTileLayout(shape), dst, outputLayout.GetTileLayout(shape),
                                 shape, peer);
                            copy.FinalizeBlockLoop();
                            aclshmemx_mte_quiet();
                            aclshmemx_signal_op(sync.Complete(slot), 1, ACLSHMEM_SIGNAL_ADD, peer);
                        }
                    }
                    pair.Drain(complete);
                }
            }
            // Reuse local publication credits only. The data itself is disjoint.
            if (r + Plan::kSlots < plan.rounds) {
                if (subcore == 1)
                    aclshmem_signal_wait_until(sync.Core(core, slot), ACLSHMEM_CMP_GE,
                                               plan.Sequence(r, publications - 1));
                SyncState::Release(slot);
            }
        }
        if (lane.coordinator) {
            for (uint32_t i = 0; i < Plan::kSlots; ++i) {
                const uint32_t slot = (plan.rounds + i) % Plan::kSlots;
                aclshmem_signal_wait_until(sync.Complete(slot), ACLSHMEM_CMP_GE, plan.Readers(slot));
            }
        }
        AscendC::SyncAll<true>();
    }
};
}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
#endif
