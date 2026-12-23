/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#ifndef DEEPEP_LARGE_EP_PIPELINE_KERNEL_HPP
#define DEEPEP_LARGE_EP_PIPELINE_KERNEL_HPP
#include "large_ep_pipeline_launch.hpp"
#include "large_ep_pipeline_sync.hpp"
#include "large_ep_chunk_schedule.hpp"
#include "peer_aggregate_kernel.hpp"
#include "terminal_get_pair.hpp"
#include "aggregate_ab_policy.hpp"
#include "peer_output_cursor.hpp"
#include "catccos/comm/tile/udma_striped_peer.hpp"
namespace deepep::ep_gmm_fused::LargeEpPipeline {
template <bool WholeRound, class Config = LargeEpN128Config, uint32_t PeerCapacity = 16U, uint32_t CursorSlots = 1U>
class Kernel {
public:
    using Params = LargeEpParams<Config>;
    using Policy = Catlass::Gemm::MmadPingpong<Catlass::Arch::Ascend950, false, false, 1, false, 2, 2, 2, 2>;
    using Block = Catlass::Gemm::Block::BlockMmadTla<Policy, typename Config::L1TileShape, typename Config::L0TileShape,
                                                     bfloat16_t, bfloat16_t, bfloat16_t, void, PeerAggregate::TileCopy>;
    using Scheduler = PeerAggregate::RoundSchedule<PeerCapacity>;
    using SegmentedOutput = PeerAggregate::SegmentedOutputFor<Scheduler::kPeerCapacity>;
    using OutputSegment = PeerAggregate::OutputSegment;
    template <int32_t CORE_TYPE = g_coreType>
    CATLASS_DEVICE void operator()(const Params& params)
    {
        if constexpr (CORE_TYPE == AscendC::AIC)
            RunAic(params);
        else
            RunAiv(params);
    }

private:
    // TP=1 multi-node aggregate launch uses the generic peer capacity even
    // for small EP sizes. The separate legacy EP16 and EP<=8 paths stay put.
    static constexpr bool kAggregateAB = DEEPEP_AB_VARIANT != 0 && PeerCapacity > 16 && !WholeRound;

    CATLASS_DEVICE void RunAic(const Params& pipeline)
    {
        const auto& params = pipeline.base;
        const uint32_t chunks = pipeline.chunks;
        const uint32_t expertsPerChunk = CeilDiv(params.problemShape.localExpertNum(), chunks);
        constexpr uint32_t m0 = Config::kM0;
        constexpr uint32_t n0 = Config::kN0;
        constexpr uint32_t k0 = Config::kK0;
        const uint32_t scheduleUnit = PeerRowRounds::Unit(kAggregateAB, params.stageRows, m0);
        const uint32_t groupsPerStage = params.stageRows / scheduleUnit;
        const uint32_t core = AscendC::GetBlockIdx();
        const uint32_t cores = AscendC::GetBlockNum();
        const uint32_t rankSize = params.problemShape.rankSize();
        const uint32_t columns = params.problemShape.n();
        const uint32_t nTiles = CeilDiv(columns, n0);
        const DataRing ring(pipeline.dataStages, kAggregateAB);
        const TailReady tail(chunks, kAggregateAB && params.problemShape.k() > columns);
        // Host validates the complete AIC/AIV implementation as one unit.
        Scheduler scheduler{params.problemShape, groupsPerStage, scheduleUnit, kAggregateAB};

        AscendC::GlobalTensor<bfloat16_t> gmA;
        AscendC::GlobalTensor<bfloat16_t> gmB;
        gmA.SetGlobalBuffer(params.ptrA);
        gmB.SetGlobalBuffer(params.ptrB);
        auto tensorA = tla::MakeTensor(gmA, params.layoutA, Catlass::Arch::PositionGM{});
        const bool localProtocol = kAggregateAB && DEEPEP_AB_VARIANT == 2 &&
            params.problemShape.k() <= columns && LocalTail::Protocol(params.problemShape.rankSize(), cores,
                pipeline.ranksPerNode, params.selfCopyCores, params.problemShape.localExpertNum(),
                pipeline.dataStages, Config::kM0, params.stageRows);
        LocalTail localTail;
        uint32_t nextTask = core;
        constexpr uint32_t stages = Config::kWorkspaceStages;
        const uint64_t stageElements = static_cast<uint64_t>(params.stageRows) * rankSize * columns;
        for (uint32_t round = 0U; scheduler.HasRound(round); ++round) {
            scheduler.UpdateCommContext(round);
            const bool split = tail.Split(round, scheduler.GetCommLoops());
            const uint32_t window = LocalTail::Window(localProtocol && scheduler.DirectExpert(),
                scheduler.GetCommLoops(), params.problemShape.localExpertNum(), ring.slots, cores, nTiles);
            const bool streamLocal = window && chunks > 1U && round + 1U == scheduler.GetCommLoops();
            bool halfIssued = false;
            const uint32_t stageIdx = round % stages;
            static_assert(stages == SignalLayout::kStages, "AIC and AIV credit counts must agree");
            bool deferred = ring.overlap && round >= stages;
            if (!ring.overlap && round >= stages) {
                // Control stage and physical data slot may have different depths.
                SyncState::WaitReleased(stageIdx);
            }
            auto stage = reinterpret_cast<__gm__ bfloat16_t*>(params.ptrSymmetric) + ring.Slot(round) * stageElements;
            {
                Catlass::Arch::Resource<Catlass::Arch::Ascend950> computeResource;
                Block block(computeResource);
                uint32_t expert = scheduler.FirstExpert();
                // Delay leading empty notifications to the first useful band,
                // clamped to the final band so every core consumes its credit.
                const uint32_t firstChunk = deferred ? Min(chunks - 1U, expert / expertsPerChunk) : 0U;
                for (uint32_t chunk = firstChunk; chunk < chunks; ++chunk) {
                    const uint32_t expertEnd = Min(params.problemShape.localExpertNum(), (chunk + 1) * expertsPerChunk);
                    for (; expert < expertEnd && scheduler.HasExpert(expert); ++expert) {
                        scheduler.UpdateLocalExpertContext(expert);
                        if (!scheduler.HasRows()) continue;
                        const auto& cache = scheduler.expertCache;
                        const uint64_t weightOffset = static_cast<uint64_t>(expert) * params.problemShape.k() * columns;
                        auto tensorB = tla::MakeTensor(gmB[weightOffset], params.layoutB, Catlass::Arch::PositionGM{});
                        for (uint32_t cursor = 0; cursor < rankSize;) {
                            const auto run = scheduler.NextContiguousRun(cursor, rankSize);
                            cursor = run.end;
                            const uint32_t rows = run.rows;
                            if (rows == 0U) continue;
                            RunPartition partition(rows, m0, kAggregateAB);
                            LocalTail::Cut localCut;
                            if (window && round + window >= scheduler.GetCommLoops() &&
                                run.begin == 0U && run.end == rankSize && cache.rowOffset[0] == 0U)
                                localCut = localTail.Reserve(partition, expert, round, run.inputOffset,
                                    run.uniformRows, params.problemShape.rankIdx(), pipeline.ranksPerNode);
                            const uint32_t taskCount = partition.blocks * nTiles;
                            const bool canSplit = split && chunk + 1 == chunks &&
                                expert + 1 == params.problemShape.localExpertNum() &&
                                run.begin == 0 && run.end == rankSize;
                            const bool descending = canSplit && (params.problemShape.rankIdx() & 1U);
                            PeerOutputCursor outputCursor(run, descending);
                            uint32_t early = partition.blocks;
                            if (canSplit) {
                                uint32_t cut = 0;
                                if (scheduler.DirectExpert()) {
                                    cut = rankSize / 2 * run.uniformRows;
                                } else if (scheduler.CompleteExpert()) {
                                    cut = cache.outputOffset[rankSize / 2] - run.inputOffset;
                                } else {
                                    for (uint32_t peer = 0; peer < rankSize / 2; ++peer) cut += cache.tokens[peer];
                                }
                                early = partition.EarlyBlocks(cut, rows, descending);
                            }
                            const uint32_t passes = early < partition.blocks ? 2U : 1U;
                            // Use a row-cost model only on full-width columns and real, equal peer slices.
                            // If all short rows were assigned to the busy cores, the lighter group
                            // must still cost no more than the old busiest group in this band.
                            const bool weighted = kAggregateAB && passes == 1U && params.problemShape.k() <= columns &&
                                run.uniformRows != 0U && columns % n0 == 0U && partition.step == 32U &&
                                partition.extra != 0U && partition.extra < partition.blocks &&
                                (partition.blocks - partition.extra) * nTiles <= cores * (m0 / 32U);
                            const uint32_t change = (descending ? partition.blocks - partition.extra :
                                                                 partition.extra) * nTiles;
                            uint32_t task = nextTask;
                            for (uint32_t pass = 0; pass < passes; ++pass) {
                              const uint32_t stop = pass == 0 ? early * nTiles : taskCount;
                              const uint32_t bandStart = pass == 0U ? 0U : early * nTiles;
                              const WeightedStripe stripe(bandStart, stop, task, cores, descending,
                                                          weighted && bandStart < change && change < stop);
                              for (task = stripe.first; task < stripe.limit; task += stripe.stride) {
                                const uint32_t mBlock = descending ? partition.blocks - 1 - task / nTiles : task / nTiles;
                                const uint32_t row = localCut.Start(partition, mBlock);
                                const uint32_t column = (task % nTiles) * n0;
                                const uint32_t tileRows = partition.Height(mBlock);
                                const uint32_t tileColumns = Min(n0, columns - column);
                                const auto shape = Catlass::GemmCoord{tileRows, tileColumns, params.problemShape.k()};
                                auto tileA = tla::GetTile(tensorA, tla::MakeCoord(run.inputOffset + row, 0U),
                                                          tla::MakeShape(tileRows, params.problemShape.k()));
                                auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, column),
                                                          tla::MakeShape(params.problemShape.k(), tileColumns));
                                SegmentedOutput output;
                                output.stage = stage;
                                output.columns = columns;
                                output.columnOffset = column;
                                output.tileColumns = tileColumns;
                                output.segmentCount = 0;
                                uint32_t firstPeer = run.begin;
                                uint32_t peerOffset = 0;
                                if constexpr (kAggregateAB) {
                                    outputCursor.Seek<true>(run, cache, row);
                                    firstPeer = outputCursor.peer;
                                    peerOffset = outputCursor.offset;
                                }
                                for (uint32_t peer = firstPeer; peer < run.end && peerOffset < row + tileRows; ++peer) {
                                    const uint32_t peerLimit = peerOffset +
                                        (run.uniformRows ? run.uniformRows : cache.tokens[peer]);
                                    const uint32_t begin = Max(row, peerOffset);
                                    const uint32_t end = Min(row + tileRows, peerLimit);
                                    if (begin < end) {
                                        output.segments[output.segmentCount++] = OutputSegment{
                                            begin - row,
                                            peer * params.stageRows + cache.rowOffset[scheduler.DirectExpert() ? 0U : peer]
                                                + (begin - peerOffset),
                                            end - begin};
                                    }
                                    peerOffset = peerLimit;
                                }
                                block(tileA, tileB, output, shape);
                              }
                              task = stripe.Next(task, cores);
                              if (pass + 1 < passes) {
                                  if (deferred) {
                                      SyncState::WaitReleased(stageIdx);
                                      // No earlier expert in this round has data. Preserve all notification
                                      // counts and their order, even on an idle core or an empty producer.
                                      for (uint32_t empty = 0; empty < firstChunk; ++empty) {
                                          SyncState::PublishChunk(stageIdx);
                                      }
                                      deferred = false;
                                  }
                                  // All AICs publish even if a core owns no tile in this half.
                                  SyncState::PublishChunk(stageIdx);
                                  halfIssued = true;
                              }
                            }
                            // Carry the global round-robin task assignment across
                            // runs/groups/experts/rounds, including zero-token groups.
                            nextTask = task - taskCount;
                        }
                    }
                    if (deferred) {
                        SyncState::WaitReleased(stageIdx);
                        // No earlier expert in this round has data. Preserve all notification
                        // counts and their order, even on an idle core or an empty producer.
                        for (uint32_t empty = streamLocal ? 1U : 0U; empty < firstChunk; ++empty) {
                            SyncState::PublishChunk(stageIdx);
                        }
                        deferred = false;
                    }
                    if (streamLocal && chunk == 0U) continue;
                    // PIPE_FIX orders the notification after all segmented stores
                    // already issued by this core, without draining the next tile.
                    if (split && chunk + 1 == chunks && !halfIssued) {
                        // Sparse or small runs can require the whole last band.
                        SyncState::PublishChunk(stageIdx);
                    }
                    if constexpr (WholeRound) {
                        Catlass::Arch::CrossCoreFlag stored(stageIdx);
                        Catlass::Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(stored);
                    } else {
                        SyncState::PublishChunk(stageIdx);
                    }
                }
                // Remote and straddling rows were already issued. Revisit the
                // disjoint local interiors, keeping their original input and slot.
                if (window && round + 1U == scheduler.GetCommLoops()) {
                    const uint32_t boundary = LocalTail::Middle(scheduler.GetCommLoops() - window,
                                                                     scheduler.GetCommLoops());
                    uint32_t prefix = 0U;
                    if (streamLocal)
                        while (prefix < localTail.count && localTail.work[prefix].round < boundary) ++prefix;
                    uint32_t task = nextTask;
                    for (uint32_t partIndex = streamLocal ? 0U : 1U; partIndex < 2U; ++partIndex) {
                        const uint32_t stop = (partIndex ? localTail.count : prefix) * 2U * nTiles;
                        for (; task < stop; task += cores) {
                            const auto& work = localTail.work[task / (2U * nTiles)];
                            const uint32_t part = (task / nTiles) % 2U;
                            const uint32_t row = work.row + (part ? work.tall : 0U);
                            const uint32_t tileRows = part ? work.small : work.tall;
                            const uint32_t column = (task % nTiles) * n0;
                            const uint32_t tileColumns = Min(n0, columns - column);
                            const uint64_t weight = static_cast<uint64_t>(work.expert) * params.problemShape.k() * columns;
                            const auto shape = Catlass::GemmCoord{tileRows, tileColumns, params.problemShape.k()};
                            auto tensorB = tla::MakeTensor(gmB[weight], params.layoutB, Catlass::Arch::PositionGM{});
                            auto tileA = tla::GetTile(tensorA, tla::MakeCoord(work.base + row, 0U),
                                                      tla::MakeShape(tileRows, params.problemShape.k()));
                            auto tileB = tla::GetTile(tensorB, tla::MakeCoord(0U, column),
                                                      tla::MakeShape(params.problemShape.k(), tileColumns));
                            SegmentedOutput output;
                            output.stage = reinterpret_cast<__gm__ bfloat16_t*>(params.ptrSymmetric) +
                                           ring.Slot(work.round) * stageElements;
                            output.columns = columns;
                            output.columnOffset = column;
                            output.tileColumns = tileColumns;
                            output.segmentCount = 0;
                            for (uint32_t begin = row; begin < row + tileRows;) {
                                const uint32_t peer = begin / work.pitch;
                                const uint32_t pos = begin - peer * work.pitch;
                                const uint32_t size = Min(work.pitch - pos, row + tileRows - begin);
                                output.segments[output.segmentCount++] = OutputSegment{
                                    begin - row, peer * params.stageRows + pos, size};
                                begin += size;
                            }
                            block(tileA, tileB, output, shape);
                        }
                        // Keep the same number of PIPE_FIX publications as G35.
                        // Every core publishes even for zero prefix or suffix tiles.
                        SyncState::PublishChunk(stageIdx);
                    }
                }
                scheduler.FinishCommContext();
                // The block destructor drains FIX_M and the operand events before
                // leaving the round. Recreate the same block in the next round
                // so no L0C event token is lost or reused before the segmented store.
            }
        }
    }
    CATLASS_DEVICE void RunAiv(const Params& pipeline)
    {
        const auto& params = pipeline.base;
        const uint32_t chunks = pipeline.chunks;
        const uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        const uint32_t subcore = AscendC::GetSubBlockIdx();
        const uint32_t rank = params.problemShape.rankIdx();
        const uint32_t ranks = params.problemShape.rankSize();
        const uint32_t columns = params.problemShape.n();
        const uint32_t cores = AscendC::GetBlockNum();
        const uint32_t selfCores = PeerCapacity > 16 ? params.selfCopyCores : Max(1U, Min(params.selfCopyCores, 16U));
        LanePlan lane(ranks, rank, cores, core, subcore, selfCores, PeerCapacity > 16);
        lane.SpreadSources(ranks, cores, selfCores, pipeline.ranksPerNode,
                           kAggregateAB, false);
        bool weavePair = false;
        uint32_t firstIndex = 0U;
        // Re-assign only dedicated inter-node workers after SpreadSources.
        // A worker owns a contiguous part of one source node. Keep the
        // original peak peer count and both QPs on exactly one AIV.
        if (kAggregateAB && DEEPEP_AB_VARIANT == 2 && params.problemShape.k() <= columns &&
            !lane.notifier && !lane.coordinator && !lane.selfOwner && lane.nodeWidth > 1U &&
            lane.world > lane.nodeWidth && lane.world % lane.nodeWidth == 0U) {
            const uint32_t width = lane.nodeWidth;
            const uint32_t remote = lane.world - width;
            const uint32_t workers = lane.stride;
            const uint32_t nodes = remote / width;
            if (workers >= nodes && workers < remote) {
                const uint32_t base = workers / nodes;
                const uint32_t peak = CeilDiv(width, base);
                if (peak <= CursorSlots && peak <= CeilDiv(remote, workers)) {
                    const uint32_t extra = workers % nodes;
                    const uint32_t cut = extra * (base + 1U);
                    const bool more = lane.core < cut;
                    const uint32_t count = base + static_cast<uint32_t>(more);
                    const uint32_t index = more ? lane.core : lane.core - cut;
                    const uint32_t node = (more ? 0U : extra) + index / count;
                    const uint32_t within = index % count;
                    const uint32_t small = width / count;
                    const uint32_t left = width % count;
                    lane.core = node * width + within * small + Min(within, left);
                    lane.peers = small + static_cast<uint32_t>(within < left);
                    lane.stride = 1U;
                    // Pair adjacent ordinals on a different XOR dimension
                    // for each source node. Map all groups (including the
                    // singletons) by the same bijection of within-node slots.
                    if (peak == 2U && width > 2U && (width & (width - 1U)) == 0U) {
                        const uint32_t delta = 1U + node % (width - 1U);
                        const uint32_t pivot = delta & (~delta + 1U);
                        const uint32_t start = node * width;
                        const uint32_t old = lane.core - start;
                        const uint32_t even = old & ~1U;
                        const uint32_t a = (even & ~pivot) | static_cast<uint32_t>((even & pivot) != 0U);
                        const uint32_t b = a ^ delta;
                        if (lane.peers == 2U) {
                            // Every double precedes the singleton suffix and
                            // starts at an even ordinal. Store a positive step.
                            weavePair = true;
                            firstIndex = static_cast<uint32_t>(a > b);
                            lane.core = start + Min(a, b);
                            lane.stride = a > b ? a - b : b - a;
                        } else {
                            lane.core = start + ((old & 1U) ? b : a);
                        }
                    }
                }
            }
        }
        const uint32_t scheduleUnit = PeerRowRounds::Unit(kAggregateAB, params.stageRows, Config::kM0);
        const bool localProtocol = kAggregateAB && DEEPEP_AB_VARIANT == 2 &&
            params.problemShape.k() <= columns && LocalTail::Protocol(params.problemShape.rankSize(), cores,
                pipeline.ranksPerNode, params.selfCopyCores, params.problemShape.localExpertNum(),
                pipeline.dataStages, Config::kM0, params.stageRows);
        ChunkCommSchedule<PeerCapacity> schedule(params.problemShape, params.stageRows / scheduleUnit, chunks,
                                                 scheduleUnit, localProtocol);
        // Only routing progress is per peer. The immutable problem shape is shared by every cursor.
        static_assert(CursorSlots * (sizeof(PeerChunkCursor) + sizeof(__gm__ int32_t*)) <= 12U * 1024U,
                      "peer state must leave space for the copy engine on the configured 32 KiB AIV stack");
        PeerChunkCursor cursors[CursorSlots];
        for (uint32_t i = 0; i < lane.peers; ++i) {
            cursors[i] = schedule.MakePeerCursor(lane.Peer(i));
        }
        const uint32_t loops = schedule.GetControlLoops();
        const DataRing ring(pipeline.dataStages, kAggregateAB);
        const TailReady tail(chunks, kAggregateAB && params.problemShape.k() > columns);
        SyncState sync(params.syncMmadFinish);
        const uint32_t window = LocalTail::Window(localProtocol && schedule.uniformOutput_,
            loops, params.problemShape.localExpertNum(), ring.slots, cores, CeilDiv(columns, Config::kN0));
        if (localProtocol && lane.coordinator) {
            // Reserved overflow lines are unused in the inline-core path.
            // 1 = disabled, otherwise 1 + first postponed round.
            aclshmemx_signal_op(sync.Overflow(1U, 0U), 0, ACLSHMEM_SIGNAL_SET, rank);
            aclshmemx_signal_op(sync.Overflow(0U, 0U), window ? 1U + loops - window : 1U,
                                ACLSHMEM_SIGNAL_SET, rank);
        }
        if (lane.notifier && !WholeRound && core < SignalLayout::kInlineCores) {
            for (uint32_t stage = 0; stage < 2; ++stage)
                aclshmemx_signal_op(sync.Core(core, stage), 0, ACLSHMEM_SIGNAL_SET, rank);
        }
        if (lane.coordinator) {
            for (uint32_t slot = 0; slot < ring.slots; ++slot)
                aclshmemx_signal_op(sync.Complete(slot), 0, ACLSHMEM_SIGNAL_SET, rank);
            for (uint32_t stage = 0; stage < 2; ++stage) {
                aclshmemx_signal_op(sync.Ready(stage), 0, ACLSHMEM_SIGNAL_SET, rank);
                if (cores > SignalLayout::kInlineCores) {
                    for (uint32_t chunk = 0; chunk < chunks + static_cast<uint32_t>(tail.enabled); ++chunk)
                        aclshmemx_signal_op(sync.Overflow(stage, chunk), 0, ACLSHMEM_SIGNAL_SET, rank);
                }
            }
        }
        aclshmemx_barrier_all_vec();
        // The original entry barrier covers the sender's explicit decision.
        // The receiver must consult its source even when its OWN route is
        // ineligible. A disabled sender encodes 1 and never owes LocalDone.
        // A peer can reset its words before the next entry barrier once
        // its last reader has ACKed. Protect each read by an unpaid ACK.
        uint32_t localStart = loops;
        if (localProtocol && lane.notifier && lane.peers == 1U &&
            rank / pipeline.ranksPerNode == lane.Peer(0U) / pipeline.ranksPerNode &&
            schedule.HasPeerInput(lane.Peer(0U), 0U)) {
            const uint32_t sourceRank = lane.Peer(0U);
            auto* control = static_cast<__gm__ int32_t*>(aclshmem_ptr(sync.Overflow(0U, 0U), sourceRank));
            const int32_t decision = aclshmem_signal_wait_until(control, ACLSHMEM_CMP_GE, 1);
            if (decision > 1) {
                const uint32_t first = static_cast<uint32_t>(decision - 1);
                // Packed input rounds form a prefix. If it ends before this
                // boundary, the sender does not need any deferred ACK from us.
                if (first < loops && schedule.HasPeerInput(sourceRank, first)) localStart = first;
            }
        }
        Catlass::Arch::Resource<Catlass::Arch::Ascend950> resource;
        typename Config::BlockComm copy(resource, params.blockCommParams);
        AscendC::GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrC));
        const auto sourceLayout = Catlass::layout::RowMajor(params.stageRows, columns);
        const auto& outputLayout = params.layoutTagComm;
        uint32_t expected[SignalLayout::kDataSlots]{};
        for (uint32_t round = 0; round < loops; ++round) {
            const uint32_t stage = round % 2;
            const uint32_t slot = ring.Slot(round);
            const bool split = tail.Split(round, loops);
            const uint32_t publications = chunks + static_cast<uint32_t>(split);
            const uint32_t sequenceBase = tail.Base(round);
            if constexpr (WholeRound) {
                Catlass::Arch::CrossCoreFlag stored(stage);
                Catlass::Arch::CrossCoreWaitFlag(stored);
                AscendC::SyncAll<true>();
                if (lane.coordinator) {
                    aclshmemx_signal_op(sync.Ready(stage), sequenceBase + 1, ACLSHMEM_SIGNAL_SET, rank);
                }
            } else if (lane.notifier) {
                // First visible value is at least the original second prefix.
                // Coordinator and cross-node readers keep the old sequence.
                const bool streamLocal = window && chunks > 1U && round + 1U == loops;
                for (uint32_t chunk = streamLocal ? 1U : 0U; chunk < publications; ++chunk) {
                    SyncState::WaitChunk(stage);
                    if (core < SignalLayout::kInlineCores) {
                        aclshmemx_signal_op(sync.Core(core, stage), tail.Sequence(round, chunk, split),
                                            ACLSHMEM_SIGNAL_SET, rank);
                    } else {
                        // Separate counters prevent a fast producer's later chunk from satisfying an earlier prefix.
                        aclshmemx_signal_op(sync.Overflow(stage, chunk), 1, ACLSHMEM_SIGNAL_ADD, rank);
                    }
                }
            } else if (lane.coordinator) {
                const bool remember = kAggregateAB && DEEPEP_AB_VARIANT == 2 && !tail.enabled;
                RoundReadyMask marks(remember, cores, publications,
                                     tail.Sequence(round, publications - 1U, split));
                for (uint32_t chunk = 0; chunk < publications; ++chunk) {
                    const int32_t sequence = tail.Sequence(round, chunk, split);
                    for (uint32_t producer = 0; producer < Min(cores, SignalLayout::kInlineCores); ++producer) {
                        if (chunk != 0U && marks.Seen(producer)) continue;
                        const int32_t observed = aclshmem_signal_wait_until(sync.Core(producer, stage), ACLSHMEM_CMP_GE, sequence);
                        if (chunk + 1U < publications) marks.Observe(producer, observed);
                    }
                    if (cores > SignalLayout::kInlineCores)
                        aclshmem_signal_wait_until(sync.Overflow(stage, chunk), ACLSHMEM_CMP_GE,
                                                   SignalLayout::OverflowTarget(chunk == chunks ? 0U : round, cores));
                    aclshmemx_signal_op(sync.Ready(stage), sequence, ACLSHMEM_SIGNAL_SET, rank);
                }
            }
            // This is the only remaining release, and its paired AIC
            // consumes it to publish the final round. There is no r+3.
            // The earlier release still checks the final physical write.
            const bool frontJoin = window && ring.overlap &&
                round + SignalLayout::kStages + 1U == loops && ring.WriteLead() == 3U;
            if (frontJoin) {
                AscendC::SyncAll<true>();
                SyncState::Release(stage);
            }
            // Each reader still finishes all its own earlier GET, quiet and
            // ACK work before its next round. The last round still joins all
            // readers. No worker has an outstanding GET at kernel exit.
            // A source and receiver need not make the same decision. All
            // participating *sources* have loops==experts. Recover their split
            // from the explicit source decision even on an inactive receiver.
            if (round + 1U == loops && (window || round >= localStart)) {
                const uint32_t phases = chunks > 1U ? 2U : 1U;
                for (uint32_t phase = 1U; phase <= phases; ++phase) {
                    // Sender-side completion of all late local stores. The coordinator
                    // publishes before entering the terminal readers' wait. A receiver never
                    // has to return a delayed ACK to make this publication possible.
                    if (window) {
                        const int32_t seq = static_cast<int32_t>(tail.Base(loops) + phase);
                        if (lane.notifier) {
                            SyncState::WaitChunk(stage);
                            aclshmemx_signal_op(sync.Core(core, stage), seq, ACLSHMEM_SIGNAL_SET, rank);
                        } else if (lane.coordinator) {
                            for (uint32_t producer = 0; producer < cores; ++producer)
                                aclshmem_signal_wait_until(sync.Core(producer, stage), ACLSHMEM_CMP_GE, seq);
                            aclshmemx_signal_op(sync.Overflow(1U, 0U), phase, ACLSHMEM_SIGNAL_SET, rank);
                        }
                    }
                    if (round >= localStart) {
                        const uint32_t peer = lane.Peer(0U);
                        const uint32_t middle = LocalTail::Middle(localStart, params.problemShape.localExpertNum());
                        const uint32_t lo = phase == 1U ? localStart : middle;
                        const uint32_t hi = phase == phases ? loops : Min(loops, middle);
                        // Each read is covered by an outstanding ACK. An empty
                        // second interval may already be in the next invocation.
                        if (lo >= hi || !schedule.HasPeerInput(peer, lo)) continue;
                        auto* doneWord = static_cast<__gm__ int32_t*>(aclshmem_ptr(sync.Overflow(1U, 0U), peer));
                        aclshmem_signal_wait_until(doneWord, ACLSHMEM_CMP_GE, phase);
                        for (uint32_t prior = lo; prior < hi; ++prior) {
                            auto& cursor = cursors[0];
                            cursor.BeginRound(prior);
                            if (!cursor.HasInput()) continue;
                            const auto piece = cursor.AdvanceThroughChunk(chunks, params.problemShape);
                            const uint32_t priorSlot = ring.Slot(prior);
                            AscendC::GlobalTensor<bfloat16_t> priorSource;
                            priorSource.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrSymmetric) +
                                (static_cast<uint64_t>(priorSlot) * ranks + rank) * params.stageRows * columns);
                            const Catlass::MatrixCoord srcOffset{piece.stageRow, 0};
                            const Catlass::MatrixCoord dstOffset{piece.outputRow, 0};
                            const Catlass::MatrixCoord shape{piece.rows, columns};
                            auto src = priorSource[sourceLayout.GetOffset(srcOffset)];
                            auto dst = output[outputLayout.GetOffset(dstOffset)];
                            copy.InitBlockLoop();
                            copy(src, sourceLayout.GetTileLayout(shape), dst, outputLayout.GetTileLayout(shape), shape, peer);
                            copy.FinalizeBlockLoop();
                            aclshmemx_mte_quiet();
                            aclshmemx_signal_op(sync.Complete(priorSlot), 1, ACLSHMEM_SIGNAL_ADD, peer);
                        }
                    }
                }
            }
            if (round < localStart && lane.peers != 0) {
                AscendC::GlobalTensor<bfloat16_t> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.ptrSymmetric) +
                    (static_cast<uint64_t>(slot) * ranks + rank) * params.stageRows * columns);
                uint32_t active = 0;
                __gm__ int32_t* readyWords[CursorSlots];
                for (uint32_t i = 0; i < lane.peers; ++i) {
                    cursors[i].BeginRound(round);
                    if (cursors[i].HasInput()) {
                        readyWords[i] = static_cast<__gm__ int32_t*>(aclshmem_ptr(sync.Ready(stage), lane.Peer(i)));
                        ++active;
                    }
                }
                // The AIV owns both QP pairs and both cursors for the
                // whole call. Only the order of inspecting its peers changes.
                const uint32_t flip = weavePair ? firstIndex ^ ((core + round) & 1U) : 0U;
                // Only in the two rounds before the terminal round,
                // issue roughly one pair in four in two steps. Use the
                // existing first-peer completion path, never a delay loop.
                const uint32_t leftRounds = loops - round;
                const bool pace = weavePair && loops >= 3U && leftRounds >= 2U && leftRounds <= 3U &&
                    ((core + ((rank / pipeline.ranksPerNode) << 1U) + round) & 3U) == 0U;
                while (active != 0) {
                    TerminalGetPair pair(ranks);
                    const CompleteTerminalGet completeTerminal{sync.Complete(slot)};
                    // Remember one skipped cross-node source. If a later GET is
                    // terminal, retry the earlier source once before draining.
                    uint32_t retry = lane.peers;
                    for (uint32_t turn = 0; turn <= lane.peers; ++turn) {
                        const bool revisit = turn == lane.peers;
                        if (revisit && (retry == lane.peers || !pair.HasPending())) break;
                        const uint32_t i = revisit ? retry : (turn ^ flip);
                        auto& cursor = cursors[i];
                        if (!cursor.HasInput()) continue;
                        const uint32_t peer = lane.Peer(i);
                        const uint32_t next = cursor.NextNonEmptyChunk(params.problemShape);
                        const bool late = tail.Late(peer, rank, ranks);
                        const int32_t wanted = tail.Wanted(sequenceBase, next, late);
                        // Readiness is nonnegative and monotonically increasing per stage.
                        // If several peers share this lane, take a snapshot and service
                        // any ready peer before polling a stalled peer again.
                        const int32_t ready = aclshmem_signal_wait_until(readyWords[i], ACLSHMEM_CMP_GE,
                                                                         pair.ReadinessTarget(active, wanted));
                        if (ready < wanted) {
                            // ReadinessTarget is zero with a deferred ACK: the
                            // revisit must never block a producer's slot reuse.
                            if (pair.HasPending()) {
                                if (revisit || retry == lane.peers) break;
                                turn = lane.peers - 1;
                                continue;
                            }
                            if (kAggregateAB && Catccos::Comm::Tile::UseStripedPeer(rank, peer, pipeline.ranksPerNode))
                                retry = i;
                            continue;
                        }
                        const uint32_t prefix = lane.selfOwner ? next + 1 :
                            tail.Prefix(sequenceBase, static_cast<uint32_t>(ready), late);
                        const auto transfer = cursor.AdvanceThroughChunk(prefix, params.problemShape);
                        uint32_t offset = 0;
                        uint32_t rows = transfer.rows;
                        if (lane.selfOwner) {
                            const uint32_t perWorker = CeilDiv(rows, selfCores);
                            offset = lane.selfWorker * perWorker;
                            rows = Min(perWorker, offset < rows ? rows - offset : 0U);
                        }
                        if (rows != 0) {
                            const Catlass::MatrixCoord shape{rows, columns};
                            const Catlass::MatrixCoord srcOffset{transfer.stageRow + offset, 0};
                            const Catlass::MatrixCoord dstOffset{transfer.outputRow + offset, 0};
                            auto src = source[sourceLayout.GetOffset(srcOffset)];
                            auto dst = output[outputLayout.GetOffset(dstOffset)];
                            if (PeerCapacity > 16 && Catccos::Comm::Tile::UseStripedPeer(rank, peer, pipeline.ranksPerNode)) {
                                Catccos::Comm::Tile::StripedGetRows(
                                    reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ bfloat16_t*>(dst.GetPhyAddr())),
                                    reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ bfloat16_t*>(src.GetPhyAddr())),
                                    rows, columns * sizeof(bfloat16_t), peer);
                                const uint32_t nextIndex = (turn + 1U) ^ flip;
                                const bool nextCrossPeerHasInput = !pace && !revisit && (retry < lane.peers ||
                                    (turn + 1U < lane.peers && cursors[nextIndex].HasInput() &&
                                     Catccos::Comm::Tile::UseStripedPeer(
                                        rank, lane.Peer(nextIndex), pipeline.ranksPerNode)));
                                if (pair.AfterPost(peer, !cursor.HasInput(), nextCrossPeerHasInput, completeTerminal)) {
                                    --active;
                                    continue;
                                }
                                Catccos::Comm::Tile::FinishStripedPeer(peer);
                            } else {
                                copy.InitBlockLoop();
                                copy(src, sourceLayout.GetTileLayout(shape), dst, outputLayout.GetTileLayout(shape),
                                     shape, peer);
                                copy.FinalizeBlockLoop();
                            }
                        }
                        if (!cursor.HasInput()) {
                            --active;
                            if (!lane.selfOwner || lane.selfWorker == 0) {
                                aclshmemx_mte_quiet();
                                aclshmemx_signal_op(sync.Complete(slot), 1, ACLSHMEM_SIGNAL_ADD, peer);
                            }
                        }
                    }
                    pair.Drain(completeTerminal);
                }
            }
            if (lane.coordinator) {
                expected[slot] += schedule.GetExpectedReaders(round);
                if constexpr (!kAggregateAB || DEEPEP_AB_VARIANT != 2) {
                    aclshmem_signal_wait_until(sync.Complete(slot), ACLSHMEM_CMP_GE, expected[slot]);
                } else if (round + 1 == loops) {
                    // With complete residency this is the only remote ACK wait.
                    // Otherwise each re-use has already waited for that slot's
                    // cumulative count, before the corresponding write credit.
                    for (uint32_t last = 0; last < ring.slots; ++last)
                        aclshmem_signal_wait_until(sync.Complete(last), ACLSHMEM_CMP_GE, expected[last]);
                } else if (round + ring.WriteLead() < loops) {
                    const uint32_t reuse = ring.ReuseSlot(round);
                    if (reuse < ring.slots)
                        aclshmem_signal_wait_until(sync.Complete(reuse), ACLSHMEM_CMP_GE, expected[reuse]);
                }
            }
            // The penultimate round has no reuse credit to hand out.
            // Peer drains and per-generation ACKs remain above this branch.
            if (!frontJoin && ring.NeedsJoin(kAggregateAB && DEEPEP_AB_VARIANT == 2 && cores > 1U && params.problemShape.k() <= columns, round, loops)) {
                // Joins every local self worker as well as coordinator's remote
                // completion wait. Both subblocks must release each paired AIC.
                AscendC::SyncAll<true>();
            }
            if (!frontJoin && round + 2 < loops) SyncState::Release(stage);
        }
    }
};
}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
#endif
