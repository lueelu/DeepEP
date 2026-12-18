// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Private methods included by Ascend950AllToAllVGroupedMatmul.
#if defined(DEEPEP_EP_GMM_V3)
    CATLASS_DEVICE static V3ForwardPlan V3Plan(Params const& p)
    {
        return {p.problemShape.rankSize(), p.problemShape.rankIdx(), p.problemShape.localExpertNum()};
    }

    CATLASS_DEVICE static void V3Signal(const V3ForwardPlan& plan, __gm__ int32_t* words,
                                        uint32_t batch, uint32_t dest)
    {
        aclshmemx_signal_op(words + 8U * plan.SignalIndex(batch, dest), 1, ACLSHMEM_SIGNAL_ADD, dest);
    }

    CATLASS_DEVICE void RunV3Aiv(Params const& p)
    {
        const auto plan = V3Plan(p);
        const uint32_t k = p.problemShape.k();
        const uint32_t sub = AscendC::GetSubBlockIdx(), cores = AscendC::GetBlockNum();
        const uint32_t group = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        const V3ForwardLane lane{plan, group, sub};
        const uint32_t count = plan.Releases();
        auto* words = reinterpret_cast<__gm__ int32_t*>(p.syncMmadFinish);
        auto* staging = reinterpret_cast<__gm__ ElementA*>(p.ptrSymmetric);
        AscendC::GlobalTensor<ElementA> gmA, gmDst;
        gmA.SetGlobalBuffer(p.ptrA);
        gmDst.SetGlobalBuffer(staging);
        BlockComm copy(resource, p.blockCommParams, p.localCopyColumns);
        // The region belongs exclusively to this invocation. The same-stream
        // entry barrier prevents any peer writing while the previous invocation
        // still has a reader or an outstanding put on any rank.
        // SET may clean a whole 64-byte cache line. Both 32-byte words on
        // a line have the same initializer, before any atomic ADD can start.
        for (uint32_t i = 2 * AscendC::GetBlockIdx(); i < count; i += 2 * cores * AscendC::GetSubBlockNum()) {
            aclshmemx_signal_op(words + 8 * i, 0, ACLSHMEM_SIGNAL_SET, plan.rank);
            if (i + 1 < count) aclshmemx_signal_op(words + 8 * (i + 1), 0, ACLSHMEM_SIGNAL_SET, plan.rank);
        }
        aclshmemx_barrier_all_vec();
        copy.InitBlockLoop();
        for (uint32_t b = 0; b < plan.Batches(); ++b) {
            const uint32_t first = plan.At(b), last = plan.At(b + 1);
            // D puts all self and local-node traffic on subcore 0. The self
            // owner subdivides by the physical MTE block size, not stageRows.
            // The same D owner handles all four local head segments.
            if (sub == 0 && lane.count != 0 && (b == 0 || b >= V3ForwardPlan::kHead)) {
                const uint32_t dest = lane.Peer(0);
                const uint32_t stop = b == 0 ? V3ForwardPlan::kHead : b + 1U;
                for (uint32_t slot = b; slot < stop; ++slot) {
                    const uint32_t e = plan.At(slot);
                    const uint32_t srcRow = plan.Prefix(dest * plan.experts + e);
                    const uint32_t blockRows = plan.Prefix(dest * plan.experts + plan.At(slot + 1U)) - srcRow;
                    const uint32_t dstRow = plan.Address(dest, plan.rank, slot, e);
                    const uint32_t step = dest == plan.rank ? p.blockCommParams.BlockShape().row() : blockRows;
                    for (uint32_t r = 0; r < blockRows; r += step) {
                        const MatrixCoord shape{Min(step, blockRows - r), k};
                        const auto layoutTile = p.layoutTagA.GetTileLayout(shape);
                        copy(gmA[uint64_t(srcRow + r) * k], layoutTile,
                             gmDst[uint64_t(dstRow + r) * k], layoutTile, shape, dest);
                    }
                }
                copy.CompleteForSignal();
                V3Signal(plan, words, b, dest);
            }

            // First post up to two cross-node transfers. In a grouped build
            // release the local rows before waiting for either cross-node CQ.
            // Drain each pair before submitting the next one on EP128.
            const uint32_t groups = b == 0 ? 2U : 1U;
            uint32_t next = 0, pending = 0;
            for (uint32_t g = 0; g < groups; ++g) {
                if (sub == 1) {
                    const bool defer = (groups > 1 && g == 0);
                    while (pending < lane.count) {
                        const uint32_t limit = Min(lane.count, pending + 2U);
                        for (; next < limit; ++next) {
                            const uint32_t dest = lane.Peer(next);
                            const uint32_t begin = plan.Prefix(dest * plan.experts + first);
                            const uint32_t rows = plan.Prefix(dest * plan.experts + last) - begin;
                            const uint32_t out = plan.Address(dest, plan.rank, b, first);
                            auto* src = reinterpret_cast<__gm__ uint8_t*>(p.ptrA + uint64_t(begin) * k);
                            auto* dst = reinterpret_cast<__gm__ uint8_t*>(staging + uint64_t(out) * k);
                            Comm::Tile::StripedPutRows(dst, src, rows, k * sizeof(ElementA), dest);
                        }
                        if (defer) break;
                        for (; pending < next; ++pending) {
                            const uint32_t dest = lane.Peer(pending);
                            Comm::Tile::FinishStripedPeer(dest);
                            V3Signal(plan, words, b, dest);
                        }
                    }
                }
                const uint32_t seq = plan.Sequence(b, g);
                // The previous credit guards flag reuse only. Finish the independent
                // sends and ADDs above before consuming it, still before publication.
                if (seq && plan.Fence(seq - 1U)) {
                    Catlass::Arch::CrossCoreWaitFlag(flagAicFinishStore[(seq - 1U) % WORKSPACE_STAGES]);
                }
                const int32_t expected = static_cast<int32_t>(plan.Expected(seq));
                // Both members of a pair check the same immutable local word.
                // No root-only release and no join with unrelated senders.
                aclshmem_signal_wait_until(words + 8U * seq, ACLSHMEM_CMP_EQ, expected);
                Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(flagAivFinishComm[seq % WORKSPACE_STAGES]);
            }
        }
        copy.FinalizeBlockLoop();
    }

    CATLASS_DEVICE void RunV3Aic(Params const& p)
    {
        const auto plan = V3Plan(p);
        const uint32_t n = p.problemShape.n(), k = p.problemShape.k();
        const uint32_t nTiles = CeilDiv(n, L1_TILE_N), cores = AscendC::GetBlockNum();
        uint32_t nextTask = AscendC::GetBlockIdx();
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(p.ptrB);
        ExpertRows::Block<BlockMmad> block{resource};
        for (uint32_t seq = 0; seq < plan.Releases(); ++seq) {
            Catlass::Arch::CrossCoreWaitFlag(flagAivFinishComm[seq % WORKSPACE_STAGES]);
            const bool head = seq == 0;
            const uint32_t b = head ? 0U : seq - 1U;
            const uint32_t stop = head ? V3ForwardPlan::kHead : plan.At(b + 1U);
            for (uint32_t e = plan.At(b); e < stop; ++e) {
                // The local release consumes complete tiles only. The next
                // release joins the remaining local rows to cross-node rows.
                const uint32_t frontier = plan.Frontier(e, L1_TILE_M);
                const uint32_t begin = head ? 0U : frontier;
                const uint32_t end = head ? frontier : plan.ranks * plan.PerSource(e);
                const uint32_t tasks = CeilDiv(end - begin, L1_TILE_M) * nTiles;
                auto tensorB = tla::MakeTensor(gmB[uint64_t(e) * layout::Capacity(p.layoutTagB)],
                                               p.layoutB, Catlass::Arch::PositionGM{});
                V3TileCursor cursor(nextTask, cores, nTiles);
                uint32_t task = nextTask;
                for (; task < tasks; task += cores, cursor.Next()) {
                    const uint32_t first = begin + cursor.row * L1_TILE_M;
                    const uint32_t tileM = Min(L1_TILE_M, end - first);
                    const uint32_t column = cursor.column * L1_TILE_N, tileN = Min(L1_TILE_N, n - column);
                    ExpertRows::Span spans[BlockMmadScheduler::MoeConstraints::RANK_SIZE_LIMIT];
                    plan.Map(spans, head ? e : b, e, first, tileM);
                    const ExpertRows::RowWindow window{spans, 0, tileM};
                    ExpertRows::Input input{reinterpret_cast<__gm__ ElementA*>(p.ptrSymmetric), window, k, 0U, k};
                    ExpertRows::Output output{p.ptrC, window, n, column, tileN};
                    auto weight = tla::GetTile(tensorB, tla::MakeCoord(0U, column), tla::MakeShape(k, tileN));
                    block(input, weight, output, GemmCoord{tileM, tileN, k});
                }
                nextTask = task - tasks;
            }
            if (plan.Fence(seq)) {
                Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(flagAicFinishStore[seq % WORKSPACE_STAGES]);
            }
        }
    }
#endif  // DEEPEP_EP_GMM_V3
