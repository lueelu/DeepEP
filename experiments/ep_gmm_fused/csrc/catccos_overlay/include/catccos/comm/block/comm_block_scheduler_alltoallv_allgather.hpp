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

#ifndef CATCCOS_COMM_BLOCK_SCHEDULER_ALLTOALLV_ALLGATHER
#define CATCCOS_COMM_BLOCK_SCHEDULER_ALLTOALLV_ALLGATHER

#include "catlass/catlass.hpp"
#include "catlass/detail/alignment.hpp"
#include "catlass/matrix_coord.hpp"

#include "catccos/catccos.hpp"
#include "catccos/detail/remote_copy_type.hpp"
#include "catccos/symm_coord.hpp"
#include "catccos/dgemm/alltoallv_allgather_problem_shape.hpp"
#include "catccos/dgemm/forward_stage_schedule.hpp"

namespace Catccos::Comm::Block {

using Catlass::MatrixCoord;

template <class MoeConstraints_ = DGemm::DefaultMoeConstraints>
struct BlockCommSchedulerAllToAllVAllGather {
    using MoeConstraints = MoeConstraints_;
    using ProblemShape = DGemm::AllToAllVAllGatherProblemShape;

    ProblemShape problemShape;
    MatrixCoord commShape;
    MatrixCoord blockShape;
    MatrixCoord blockGrid;

    DGemm::ForwardStageWindow window{1};
    uint32_t commLoops;
    uint32_t coreLoops;

    uint32_t inputSplitList[MoeConstraints::EP_SIZE_LIMIT]{0};     // Tokens sent to each EP
    uint64_t inputOffsetList[MoeConstraints::EP_SIZE_LIMIT]{0};    // Data offset for each EP
    uint32_t outputSplitList[MoeConstraints::RANK_SIZE_LIMIT]{0};  // Tokens received from each rank

    // The packed path uses one completion per nonempty peer transfer. This
    // bounds cumulative counters by sum(rows) / pitch + ranks * experts
    // plus partial batches, independently of the MTE sub-block size.
    bool whole{false};
    static constexpr uint32_t CursorCount = DGemm::ForwardGPolicy::Whole ? MoeConstraints::RANK_SIZE_LIMIT : 1;
    DGemm::ForwardTxCursor outgoing[CursorCount];
    DGemm::ForwardBatchCursor incoming[CursorCount];

    DGemm::ForwardResident resident{};

    uint32_t localStart{0}, localEnd{0};

    CATLASS_DEVICE void LocalSegment(uint32_t seq, uint32_t phases)
    {
        const bool active = phases > 1 && seq < phases;
        localStart = active ? resident.PreviewBegin(seq) : 0U;
        localEnd = active ? resident.PreviewEnd(seq) : 0U;
    }


    // The head is contiguous for local peers and single-expert for remote
    // peers. Silent local rounds 1..head-1 still participate in all credits.
    template <bool Send>
    CATLASS_DEVICE uint32_t ResidentCount(uint32_t peer, uint32_t round) const
    {
        const auto& r = resident;
        const bool localHead = round < r.head && r.Local(problemShape.rankIdx(), peer);
        if (localHead && round) return 0;
        if (r.Closed()) return 1;
        const uint32_t last = localHead ? r.head : r.Last(round);
        for (uint32_t e = r.First(round); e < last; ++e) {
            if (Send ? problemShape.localTokensPerExpert(peer, e)
                     : problemShape.globalTokensPerLocalExpert(peer, e)) return 1;
        }
        return 0;
    }

    CATLASS_DEVICE DGemm::ForwardRowRange ResidentSend(uint32_t peer, uint32_t round)
    {
        const auto& r = resident;
        const bool localHead = round < r.head && r.Local(problemShape.rankIdx(), peer);
        if (localHead && round) return {0, 0};
        const bool cut = localHead && localEnd && r.Closed();
        const uint32_t first = cut ? localStart : r.First(round);
        const uint32_t last = cut ? localEnd : (localHead ? r.head : r.Last(round));
        if (r.Closed()) {
            const uint32_t g = peer * r.groups;
            const uint32_t base = r.Prefix(g + first);
            return {base - r.Prefix(g), r.Prefix(g + last) - base};
        }
        // Move along the true prefix once. A speculative prepost may inspect
        // the same cut twice or move back one round before its normal pass.
        auto& c = outgoing[peer];
        if (c.next == round + 1) return {c.offset, c.rows};
        if (c.next && c.next > round + 1) c.next = c.offset = c.rows = c.edge.expert = 0;
        uint32_t offset = c.offset + c.rows;
        for (uint32_t e = c.edge.expert; e < first; ++e) {
            offset += problemShape.localTokensPerExpert(peer, e);
        }
        uint32_t rows = 0;
        for (uint32_t e = first; e < last; ++e) rows += problemShape.localTokensPerExpert(peer, e);
        c.edge.expert = last;
        c.next = round + 1;
        c.offset = offset;
        c.rows = rows;
        return {offset, rows};
    }

    CATLASS_DEVICE uint32_t ResidentAddress(uint32_t peer, uint32_t round)
    {
        if (resident.PackForward(problemShape.n(), problemShape.k())) {
            const uint32_t src = problemShape.rankIdx();
            const uint32_t rows = ResidentSend(peer, round).rows;
            if (round >= resident.head) return resident.PackedSingle(round, src, rows);
            // Each local segment keeps its original true prefix in the shared stripe.
            if (resident.Local(src, peer)) return resident.PackedLocal(src % resident.width, ResidentSend(peer, round).start);
            const uint32_t ordinal = src < peer ? src : src - resident.width;
            return resident.PackedRemote(round, ordinal, rows);
        }
        const uint32_t before = round < resident.head ? ResidentSend(peer, round).start : 0;
        return resident.Address(problemShape.rankIdx(), round, before);
    }

    CATLASS_DEVICE uint32_t CompletionCount(const MatrixCoord& shape) const
    {
        return whole ? uint32_t(shape.row() != 0) : Numel(CeilDiv(shape, blockShape));
    }

    CATLASS_DEVICE uint32_t HeadCount(uint32_t peer) const
    {
        // Preview may coexist with a post of this same round. Read the
        // cut without advancing the cursor used by the main receive counter.
        if (resident.Enabled()) return ResidentCount<false>(peer, 0);
        auto preview = DGemm::ForwardBatchCursor{};
        const uint32_t n = whole ? preview.Next<false>(problemShape, peer, commShape.row())
                                 : Min(window.firstRows, outputSplitList[peer]);
        return CompletionCount(MatrixCoord{n, problemShape.k()});
    }

    CATLASS_DEVICE DGemm::ForwardRowRange SendRange(uint32_t peer, uint32_t round)
    {
        if (resident.Enabled()) return ResidentSend(peer, round);
        if (whole) {
            auto& cursor = outgoing[peer];
            cursor.Seek(problemShape, peer, commShape.row(), round);
            return {cursor.offset, cursor.rows};
        }
        const uint32_t start = window.Start(round);
        return {start, Min(window.Rows(round), ClipSub(inputSplitList[peer], start))};
    }

    CATLASS_DEVICE
    BlockCommSchedulerAllToAllVAllGather() = default;

    CATLASS_DEVICE
    BlockCommSchedulerAllToAllVAllGather(ProblemShape const& problemShape_, uint32_t commShapeM_,
                                         MatrixCoord const& blockShape_, uint32_t firstRows = 0, bool packExperts = false,
                                         DGemm::ForwardResident placement = {})
        : problemShape(problemShape_), blockShape(blockShape_), window(commShapeM_, firstRows)
    {
        commShape = Catlass::MakeCoord<uint32_t>(commShapeM_, problemShape.k());
        blockGrid = CeilDiv(commShape, blockShape);
        coreLoops = Numel(blockGrid) * problemShape.rankSize();
        commLoops = 0;
        whole = DGemm::ForwardGPolicy::Whole && packExperts;

        resident = placement;
        if (resident.Enabled()) {
            commLoops = resident.Rounds();
            uint64_t total = 0;
            for (uint32_t peer = 0; peer < problemShape.epSize(); ++peer) {
                if (resident.Closed()) {
                    inputOffsetList[peer] = resident.Prefix(peer * resident.groups);
                } else {
                    inputOffsetList[peer] = total;
                    for (uint32_t e = 0; e < resident.groups; ++e)
                        total += problemShape.localTokensPerExpert(peer, e);
                }
            }
            return;
        }
        int64_t tokenOffset = 0;
        for (uint32_t epIdx = 0; epIdx < problemShape.epSize(); ++epIdx) {
            uint64_t packed = 0;
            for (uint32_t localExpertIdx = 0; localExpertIdx < problemShape.localExpertNum(); ++localExpertIdx) {
                const uint32_t n = problemShape.localTokensPerExpert(epIdx, localExpertIdx);
                inputSplitList[epIdx] += n;
                if (whole) packed = DGemm::ForwardGPolicy::Place(packed, n, commShapeM_) + n;
            }
            inputOffsetList[epIdx] = tokenOffset;
            tokenOffset += inputSplitList[epIdx];
            auto sendLoops = whole ? DGemm::ForwardGPolicy::Rounds(packed, commShapeM_)
                                    : window.Count(inputSplitList[epIdx]);
            commLoops = Max(commLoops, sendLoops);
        }

        for (uint32_t rankIdx = 0; rankIdx < problemShape.rankSize(); ++rankIdx) {
            uint64_t packed = 0;
            for (uint32_t localExpertIdx = 0; localExpertIdx < problemShape.localExpertNum(); ++localExpertIdx) {
                const uint32_t n = problemShape.globalTokensPerLocalExpert(rankIdx, localExpertIdx);
                outputSplitList[rankIdx] += n;
                if (whole) packed = DGemm::ForwardGPolicy::Place(packed, n, commShapeM_) + n;
            }
            auto receiveLoops = whole ? DGemm::ForwardGPolicy::Rounds(packed, commShapeM_)
                                    : window.Count(outputSplitList[rankIdx]);
            commLoops = Max(commLoops, receiveLoops);
        }
    }

    CATLASS_DEVICE
    uint32_t GetCommLoops() const
    {
        return commLoops;
    }

    CATLASS_DEVICE
    uint32_t GetActualReceiveAccum(uint32_t commIdx)
    {
        if (resident.Enabled()) {
            if (resident.Closed()) {
                return commIdx && commIdx < resident.head ? resident.ranks - resident.width : resident.ranks;
            }
            uint32_t count = 0;
            for (uint32_t p = 0; p < resident.ranks; ++p) count += ResidentCount<false>(p, commIdx);
            return count;
        }
        auto commTokens = window.Rows(commIdx);
        int64_t actualReceivedAccum = 0;
        for (uint32_t rankIdx = 0; rankIdx < problemShape.rankSize(); ++rankIdx) {
            auto actualTokens = whole ? incoming[rankIdx].template Next<false>(problemShape, rankIdx, commShape.row())
                                      : Min(commTokens, ClipSub(outputSplitList[rankIdx], window.Start(commIdx)));
            MatrixCoord actualReceiveShape{actualTokens, problemShape.k()};
            actualReceivedAccum += CompletionCount(actualReceiveShape);
        }
        return actualReceivedAccum;
    }

    CATLASS_DEVICE
    uint32_t GetCoreLoops(uint32_t commIdx) const
    {
        (void)commIdx;
        return coreLoops;  // Upper bound independent of commIdx
    }

    CATLASS_DEVICE
    uint32_t GetBlockCount() const
    {
        return Numel(blockGrid);
    }

    struct Iter {
        uint32_t taskIdx{0};
        uint32_t coreLoops{0};

        CATLASS_DEVICE
        void Next()
        {
            taskIdx += AscendC::GetBlockNum();
        }

        CATLASS_DEVICE
        bool End()
        {
            return (AscendC::GetSubBlockIdx() == 1) || (taskIdx >= coreLoops);
        }
    };

    CATLASS_DEVICE
    Iter Begin(uint32_t commIdx) const
    {
        uint32_t taskIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        return {taskIdx, GetCoreLoops(commIdx)};
    }

    CATLASS_DEVICE
    SymmMatrixCoord GetBlockOffset(Iter const& iter) const
    {
        auto dstRankIdx = iter.taskIdx % problemShape.rankSize();
        auto blockIdx = iter.taskIdx / problemShape.rankSize();
        return GetBlockOffset(blockIdx, dstRankIdx);
    }

    CATLASS_DEVICE
    SymmMatrixCoord GetBlockOffset(uint32_t blockIdx, uint32_t dstRankIdx) const
    {
        auto blockCoord = Catlass::MakeCoord(blockIdx / blockGrid.column(), blockIdx % blockGrid.column());
        return SymmMatrixCoord{blockCoord * blockShape, problemShape.rankIdx(), dstRankIdx};
    }

    struct RemapperSrc {
        using Scheduler = BlockCommSchedulerAllToAllVAllGather<MoeConstraints>;

        Scheduler* scheduler;
        uint32_t commIdx;

        CATLASS_DEVICE
        MatrixCoord operator()(SymmMatrixCoord const& blockOffset) const
        {
            auto dstRankIdx = blockOffset.remote();
            auto dstEpIdx = dstRankIdx % scheduler->problemShape.epSize();
            auto epOffset = Catlass::MakeCoord<uint32_t>(scheduler->inputOffsetList[dstEpIdx], 0);
            const auto cut = scheduler->SendRange(dstEpIdx, commIdx);
            auto commOffset = Catlass::MakeCoord<uint32_t>(cut.start, 0);
            return epOffset + commOffset + blockOffset.GetMatrixCoord();
        }

        CATLASS_DEVICE
        MatrixCoord GetResidueShape(SymmMatrixCoord const& blockOffset) const
        {
            auto dstRankIdx = blockOffset.remote();
            auto dstEpIdx = dstRankIdx % scheduler->problemShape.epSize();
            const auto cut = scheduler->SendRange(dstEpIdx, commIdx);
            const MatrixCoord actualCommShape{cut.rows, scheduler->commShape.column()};
            return ClipSub(actualCommShape, MatrixCoord(blockOffset.GetMatrixCoord()));
        }
    };

    CATLASS_DEVICE
    const RemapperSrc GetRemapperSrc(uint32_t commIdx)
    {
        return {this, commIdx};
    }

    CATLASS_DEVICE
    MatrixCoord RemapActualBlockShape(SymmMatrixCoord const& blockOffset, RemapperSrc const& remapperSrc) const
    {
        return Min(blockShape, remapperSrc.GetResidueShape(blockOffset));
    }
};

}  // namespace Catccos::Comm::Block

#endif
