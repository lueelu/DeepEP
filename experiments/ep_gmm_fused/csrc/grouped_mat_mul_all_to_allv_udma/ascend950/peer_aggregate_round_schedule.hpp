/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See csrc/catccos_overlay/LICENSE.
 */
#ifndef DEEPEP_EP_GMM_PEER_AGGREGATE_ROUND_SCHEDULE_HPP
#define DEEPEP_EP_GMM_PEER_AGGREGATE_ROUND_SCHEDULE_HPP

#include "peer_row_rounds.hpp"

namespace deepep::ep_gmm_fused::PeerAggregate {

// Stream the same expert/peer slices as the AIV scheduler. Round zero
// captures A expert bases while discovering outgoing rounds. Subsequent rounds
// resume per-peer cursors; no route eligibility prepass or full GM task table.
template <uint32_t PeerCapacity = 16U, uint32_t ExpertCapacity = 64U>
class RoundSchedule {
public:
    using ProblemShape = Catccos::DGemm::AllToAllVAllGatherProblemShape;
    static constexpr uint32_t kPeerCapacity = PeerCapacity;
    static constexpr uint32_t kExpertCapacity = ExpertCapacity;

    struct ExpertCache {
        uint32_t tokens[kPeerCapacity];
        uint32_t outputOffset[kPeerCapacity];
        uint32_t rowOffset[kPeerCapacity];
    };

    struct ContiguousRun {
        uint32_t begin;
        uint32_t end;
        uint32_t rows;
        uint32_t inputOffset;
        uint32_t uniformRows{0U};
    };

    CATLASS_DEVICE RoundSchedule(const ProblemShape& shape, uint32_t groupsPerStage, uint32_t m0, bool allowDirect = false)
        : problemShape(shape),
          rankCount(shape.rankSize()),
          expertCount(shape.localExpertNum()),
          groupsPerRound(Max(1U, groupsPerStage)),
          blockM(m0)
    {
        regularSlices = allowDirect && PeerRowRounds::Enabled(blockM);
        uint32_t maxInputGroups = 0U;
        for (uint32_t peer = 0; peer < shape.epSize(); ++peer) {
            uint32_t groups = 0U;
            uint32_t freeRows = 0U;
            for (uint32_t expert = 0; expert < expertCount; ++expert) {
                const uint32_t rows = shape.localTokensPerExpert(peer * expertCount + expert);
                if (PeerRowRounds::Enabled(blockM)) {
                    PeerRowRounds::Append(rows, groupsPerRound, groups, freeRows);
                } else {
                    groups += CeilDiv(rows, blockM);
                }
            }
            maxInputGroups = Max(maxInputGroups, groups);
        }
        commLoops = PeerRowRounds::Enabled(blockM) ? maxInputGroups : CeilDiv(maxInputGroups, groupsPerRound);
    }

    CATLASS_DEVICE bool HasRound(uint32_t round) const
    {
        return round == 0U || round < commLoops;
    }
    CATLASS_DEVICE uint32_t GetCommLoops() const
    {
        return commLoops;
    }
    CATLASS_DEVICE uint32_t FirstExpert() const
    {
        return firstExpert;
    }
    CATLASS_DEVICE bool HasExpert(uint32_t expert) const
    {
        return expert < expertCount && (commIdx == 0U || activePeers != 0U);
    }

    CATLASS_DEVICE void UpdateCommContext(uint32_t round)
    {
        commIdx = round;
        if (DirectExpert()) {
            // All peers have the same cursor. Keep only the common expert and
            // remaining capacity. Empty experts consume no physical rows.
            firstExpert = nextExpert[0];
            activePeers = static_cast<uint32_t>(firstExpert < expertCount);
            remainingGroups[0] = groupsPerRound;
            return;
        }
        activePeers = 0U;
        if (round == 0U) {
            firstExpert = 0U;
            for (uint32_t peer = 0; peer < rankCount; ++peer) {
                totalGroups[peer] = 0U;
                if (PeerRowRounds::Enabled(blockM)) remainingGroups[peer] = 0U;
                nextExpert[peer] = expertCount;
                consumedGroups[peer] = 0U;
                expertCache.tokens[peer] = 0U;
                expertCache.rowOffset[peer] = 0U;
            }
        } else {
            firstExpert = expertCount;
            for (uint32_t peer = 0; peer < rankCount; ++peer) {
                if (PeerRowRounds::Enabled(blockM)) {
                    // The first pass counted rounds. Reuse its free-row
                    // scratch for the current physical round's capacity.
                    remainingGroups[peer] = totalGroups[peer] ? groupsPerRound : 0U;
                    if (totalGroups[peer]) --totalGroups[peer];
                } else {
                    remainingGroups[peer] = Min(groupsPerRound, totalGroups[peer]);
                }
                expertCache.tokens[peer] = 0U;
                expertCache.rowOffset[peer] = 0U;
                if (remainingGroups[peer] != 0U) {
                    firstExpert = Min(firstExpert, nextExpert[peer]);
                    ++activePeers;
                }
            }
        }
    }

    CATLASS_DEVICE void UpdateLocalExpertContext(uint32_t expert)
    {
        if (commIdx == 0U) {
            UpdateFirstRoundExpert(expert);
        } else {
            UpdateLaterRoundExpert(expert);
        }
    }

    CATLASS_DEVICE bool DirectExpert() const { return regularSlices && commIdx != 0U; }
    CATLASS_DEVICE bool HasRows() const { return mappedRows != 0U; }
    CATLASS_DEVICE bool CompleteExpert() const { return completeExpert; }

    CATLASS_DEVICE void UpdateFirstRoundExpert(uint32_t expert)
    {
        expertInputBase[expert] = inputOffset;
        uint32_t stride = 0U;
        if (discoverOnly) {
            // Every peer already recorded its first deferred slice. Retain
            // exact input bases and loop counts without rebuilding empty runs.
            mappedRows = 0U;
            completeExpert = false;
            for (uint32_t peer = 0; peer < rankCount; ++peer) {
                const uint32_t rows = problemShape.globalTokensPerLocalExpert(peer * expertCount + expert);
                if (peer == 0) stride = rows;
                regularSlices = regularSlices && rows == stride && rows <= groupsPerRound;
                inputOffset += rows;
                if (PeerRowRounds::Enabled(blockM)) {
                    PeerRowRounds::Append(rows, groupsPerRound, totalGroups[peer], remainingGroups[peer]);
                } else {
                    totalGroups[peer] += CeilDiv(rows, blockM);
                }
                expertCache.tokens[peer] = 0U;
            }
            return;
        }
        bool allDeferred = true;
        uint32_t source = inputOffset;
        mappedRows = 0U;
        completeExpert = true;
        for (uint32_t peer = 0; peer < rankCount; ++peer) {
            const uint32_t tokens = problemShape.globalTokensPerLocalExpert(peer * expertCount + expert);
            if (peer == 0) stride = tokens;
            regularSlices = regularSlices && tokens == stride && tokens <= groupsPerRound;
            const uint32_t before = totalGroups[peer];
            uint32_t rows = tokens;
            if (PeerRowRounds::Enabled(blockM)) {
                const uint32_t freeRows = remainingGroups[peer];
                rows = before == 0U ? Min(tokens, groupsPerRound)
                                    : (before == 1U && tokens <= freeRows ? tokens : 0U);
                if (rows != tokens && nextExpert[peer] == expertCount) {
                    nextExpert[peer] = expert;
                    consumedGroups[peer] = rows;
                }
                PeerRowRounds::Append(tokens, groupsPerRound, totalGroups[peer], remainingGroups[peer]);
            } else {
                const uint32_t after = before + CeilDiv(tokens, blockM);
                totalGroups[peer] = after;
                if (after > groupsPerRound) {
                    rows = 0U;
                    if (before <= groupsPerRound) {
                        const uint32_t take = groupsPerRound - before;
                        rows = take * blockM;
                        nextExpert[peer] = expert;
                        consumedGroups[peer] = take;
                    }
                }
            }
            expertCache.rowOffset[peer] += expertCache.tokens[peer];
            expertCache.tokens[peer] = rows;
            allDeferred = allDeferred && nextExpert[peer] != expertCount;
            expertCache.outputOffset[peer] = source;
            source += tokens;
            mappedRows += rows;
            if (peer == 0U) regularRows = rows;
            else if (rows != regularRows) regularRows = 0U;
            completeExpert = completeExpert && rows == tokens;
        }
        // Always finish the first full expert scan: outgoing rounds and source
        // bases are still needed after this round's output capacity is full.
        discoverOnly = allDeferred;
        inputOffset = source;
    }

    CATLASS_DEVICE void UpdateLaterRoundExpert(uint32_t expert)
    {
        if (DirectExpert()) {
            // All peer slices were verified equal for this expert in round
            // zero, even those skipped after the first full slot. Prefixes
            // are true row counts, so the stride can change between experts.
            const uint32_t start = expertInputBase[expert];
            const uint32_t end = expert + 1U < expertCount ? expertInputBase[expert + 1U] : inputOffset;
            regularRows = (end - start) / rankCount;
            if (regularRows > remainingGroups[0]) {
                activePeers = 0U;
                mappedRows = 0U;
                completeExpert = false;
                nextExpert[0] = expert;
                return;
            }
            mappedRows = end - start;
            completeExpert = true;
            expertCache.outputOffset[0] = start;
            expertCache.rowOffset[0] = groupsPerRound - remainingGroups[0];
            remainingGroups[0] -= regularRows;
            nextExpert[0] = expert + 1U;
            if (!remainingGroups[0]) activePeers = 0U;
            return;
        }
        uint32_t source = expertInputBase[expert];
        mappedRows = 0U;
        completeExpert = true;
        for (uint32_t peer = 0; peer < rankCount; ++peer) {
            const uint32_t tokens = problemShape.globalTokensPerLocalExpert(peer * expertCount + expert);
            const uint32_t groups = PeerRowRounds::Enabled(blockM) ? tokens : CeilDiv(tokens, blockM);
            expertCache.rowOffset[peer] += expertCache.tokens[peer];
            uint32_t startRow = 0U;
            uint32_t rows = 0U;
            if (remainingGroups[peer] != 0U && expert >= nextExpert[peer]) {
                const uint32_t skipped = consumedGroups[peer];
                const uint32_t left = groups - skipped;
                startRow = skipped * blockM;
                uint32_t take;
                if (PeerRowRounds::Enabled(blockM) && left > remainingGroups[peer] &&
                    remainingGroups[peer] != groupsPerRound) {
                    // Keep this peer's next expert intact for the next round.
                    take = remainingGroups[peer];
                } else if (left <= remainingGroups[peer]) {
                    take = left;
                    rows = tokens - startRow;
                    nextExpert[peer] = expert + 1U;
                    consumedGroups[peer] = 0U;
                } else {
                    take = remainingGroups[peer];
                    rows = take * blockM;
                    nextExpert[peer] = expert;
                    consumedGroups[peer] = skipped + take;
                }
                remainingGroups[peer] -= take;
                if (!PeerRowRounds::Enabled(blockM)) totalGroups[peer] -= take;
                if (remainingGroups[peer] == 0U) --activePeers;
            }
            expertCache.tokens[peer] = rows;
            expertCache.outputOffset[peer] = source + startRow;
            source += tokens;
            mappedRows += rows;
            if (peer == 0U) regularRows = rows;
            else if (rows != regularRows) regularRows = 0U;
            completeExpert = completeExpert && rows == tokens;
        }
    }

    CATLASS_DEVICE void FinishCommContext()
    {
        if (commIdx == 0U) {
            uint32_t maxOutputGroups = 0U;
            for (uint32_t peer = 0; peer < rankCount; ++peer) {
                const uint32_t groups = totalGroups[peer];
                maxOutputGroups = Max(maxOutputGroups, groups);
                // Packed mode stores rounds remaining, original mode stores blocks.
                totalGroups[peer] = groups - Min(groups, PeerRowRounds::Enabled(blockM) ? 1U : groupsPerRound);
            }
            commLoops = Max(commLoops, PeerRowRounds::Enabled(blockM) ? maxOutputGroups
                                                                     : CeilDiv(maxOutputGroups, groupsPerRound));
        }
    }

    CATLASS_DEVICE ContiguousRun NextContiguousRun(uint32_t begin, uint32_t limit) const
    {
        if (completeExpert && begin == 0U && limit == rankCount) {
            // Source offsets, row count and stride were verified together.
            return {0U, limit, mappedRows, expertCache.outputOffset[0], regularRows};
        }
        if (completeExpert) {
            uint32_t rows = 0U;
            uint32_t uniformRows = expertCache.tokens[begin];
            for (uint32_t peer = begin; peer < limit; ++peer) {
                rows += expertCache.tokens[peer];
                if (expertCache.tokens[peer] != uniformRows) uniformRows = 0U;
            }
            return {begin, limit, rows, expertCache.outputOffset[begin], uniformRows};
        }
        while (begin < limit && expertCache.tokens[begin] == 0U) ++begin;
        if (begin == limit) return {limit, limit, 0U, 0U};
        uint32_t rows = expertCache.tokens[begin];
        const uint32_t offset = expertCache.outputOffset[begin];
        uint32_t end = begin + 1U;
        for (; end < limit; ++end) {
            const uint32_t nextRows = expertCache.tokens[end];
            if (nextRows == 0U) continue;
            if (expertCache.outputOffset[end] != offset + rows) break;
            rows += nextRows;
        }
        return {begin, end, rows, offset};
    }

    ExpertCache expertCache;

private:
    ProblemShape problemShape;
    const uint32_t rankCount;
    const uint32_t expertCount;
    const uint32_t groupsPerRound;
    const uint32_t blockM;
    uint32_t expertInputBase[kExpertCapacity];
    uint32_t nextExpert[kPeerCapacity];
    uint32_t consumedGroups[kPeerCapacity];
    uint32_t remainingGroups[kPeerCapacity];
    uint32_t totalGroups[kPeerCapacity];
    uint32_t inputOffset{0U};
    uint32_t commLoops{0U};
    uint32_t commIdx{0U};
    uint32_t firstExpert{0U};
    uint32_t activePeers{0U};
    uint32_t mappedRows{0U};
    uint32_t regularRows{0U};
    bool regularSlices{false};
    bool discoverOnly{false};
    bool completeExpert{false};
};

}  // namespace deepep::ep_gmm_fused::PeerAggregate
#endif
