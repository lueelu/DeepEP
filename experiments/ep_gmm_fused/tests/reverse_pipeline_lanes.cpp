// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include "large_ep_lane_plan.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <set>
#include <vector>

using namespace deepep::ep_gmm_fused::LargeEpPipeline;

static void CheckOwners(uint32_t world, uint32_t cores, uint32_t selfCores)
{
    const uint32_t maxPeers = LanePlan::MaxRemotePeers(world, cores);
    const uint32_t slots = maxPeers > LanePlan::kUsualCursorSlots ? LanePlan::kMaxCursorSlots
                                                                  : LanePlan::kUsualCursorSlots;
    for (uint32_t rank = 0; rank < world; ++rank) {
        std::vector<uint32_t> acknowledgers(world);
        std::set<uint32_t> selfWorkers;
        uint32_t coordinators = 0, notifiers = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            for (uint32_t subcore = 0; subcore < 2; ++subcore) {
                const LanePlan lane(world, rank, cores, core, subcore, selfCores);
                coordinators += lane.coordinator;
                notifiers += lane.notifier;
                assert(lane.peers <= slots);
                if (lane.coordinator) assert(lane.peers == (cores == 1 ? world - 1 : 0));
                assert(lane.selfOwner == (subcore == 0 && core < selfCores));
                if (lane.selfOwner) {
                    assert(lane.selfWorker == core);
                    assert(selfWorkers.insert(lane.selfWorker).second);
                }
                for (uint32_t i = 0; i < lane.peers; ++i) {
                    const auto peer = lane.Peer(i);
                    assert(lane.selfOwner == (peer == rank));
                    if (!lane.selfOwner || lane.selfWorker == 0) ++acknowledgers.at(peer);
                }
            }
        }
        assert(coordinators == 1 && notifiers == cores && selfWorkers.size() == selfCores);
        assert(std::all_of(acknowledgers.begin(), acknowledgers.end(), [](uint32_t count) { return count == 1; }));
    }
}

static void CheckSignals(uint32_t cores)
{
    constexpr uint32_t chunks = SignalLayout::kMaxChunks;
    std::array<uint32_t, 4096 / sizeof(uint32_t)> words{};
    std::set<uint32_t> signals;
    for (uint32_t stage = 0; stage < 2; ++stage) {
        assert(signals.insert(SignalLayout::ReadyWord(stage)).second);
        assert(signals.insert(SignalLayout::CompleteWord(stage)).second);
        for (uint32_t core = 0; core < std::min(cores, SignalLayout::kInlineCores); ++core)
            assert(signals.insert(SignalLayout::CoreWord(core, stage)).second);
        for (uint32_t chunk = 0; chunk < chunks; ++chunk)
            assert(signals.insert(SignalLayout::OverflowWord(stage, chunk)).second);
    }
    assert(*signals.rbegin() < SignalLayout::kControlWords && SignalLayout::kControlWords <= words.size());
    if (cores <= SignalLayout::kInlineCores) return;
    // Let each fast producer get a full chunk sequence ahead of the last one.
    // A future chunk or the previous use of this physical stage cannot open the current gate.
    for (uint32_t round = 0; round < 6; ++round) {
        for (uint32_t core = SignalLayout::kInlineCores; core < cores; ++core) {
            for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
                auto& count = words.at(SignalLayout::OverflowWord(round % 2, chunk));
                assert(count < SignalLayout::OverflowTarget(round, cores));
                ++count;
                assert((count == SignalLayout::OverflowTarget(round, cores)) == (core == cores - 1));
            }
        }
    }
}

int main()
{
    for (uint32_t cores : {1U, 2U, 8U, 13U, 14U, 20U, 24U, 28U, 32U, 33U, 36U, 48U, 64U, 80U}) {
        for (uint32_t world : {16U, 32U, 64U, 128U}) CheckOwners(world, cores, 1);
        if (cores >= 8) CheckOwners(16, cores, 8);
        if (cores > 64) CheckOwners(64, cores, cores - 64 + 1);
        CheckSignals(cores);
    }
    // A 36-AIC group uses 32 private producer lines plus four atomic arrivals for each stage/chunk.
    assert(SignalLayout::kInlineCores == 32 && SignalLayout::OverflowTarget(0, 36) == 4);
    assert(SignalLayout::OverflowTarget(2, 36) == 8 && SignalLayout::OverflowTarget(4, 36) == 12);
    CheckOwners(128, 32, 1);
    CheckOwners(16, 32, 1);
    CheckOwners(16, 32, 16);
}
