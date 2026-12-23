// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "terminal_get_pair.hpp"
#include "large_ep_lane_plan.hpp"

using namespace deepep::ep_gmm_fused::LargeEpPipeline;
using Catccos::Comm::Tile::FinishStripedPeer;
using Catccos::Comm::Tile::StripedGetRows;
using Catccos::Comm::Tile::UseStripedPeer;

namespace Mock {
constexpr uint32_t kWorld = 128;
struct Copy {
    uint8_t* dst;
    uint8_t* src;
    std::vector<uint8_t> expected;
};
struct Peer {
    std::array<std::vector<Copy>, 2> queues;
    std::vector<Copy> checks;
    std::array<std::array<uint8_t, 256>, 2> source{}, output{};
    std::array<uint32_t, 2> ack{};
    bool needsAck = false;
};
std::array<Peer, kWorld> peers;
std::vector<std::string> events;
uint32_t slot = 0, inFlightPeak = 0;
bool mteDrained = false;
int32_t complete = 0;

bool InFlight(uint32_t peer)
{
    return !peers[peer].queues[0].empty() || !peers[peer].queues[1].empty();
}

void Reset()
{
    for (uint32_t peer = 0; peer < kWorld; ++peer) assert(!InFlight(peer));
    peers = {};
    events.clear();
    slot = inFlightPeak = 0;
    complete = 0;
    mteDrained = false;
}

void Begin(uint32_t peer, uint32_t round)
{
    auto& p = peers[peer];
    assert(!InFlight(peer) && !p.needsAck && p.checks.empty());
    slot = round % 2;
    // Source stage reuse is legal only after the previous round's sole ACK.
    assert(p.ack[slot] == round / 2);
    p.source[slot].fill(static_cast<uint8_t>(peer + round + 1));
    p.output[slot].fill(0);
    p.needsAck = true;
}

void Post(uint8_t* dst, uint8_t* src, size_t bytes, uint32_t peer, uint32_t qp)
{
    assert(qp < 2 && bytes != 0 && peers[peer].needsAck);
    Copy copy{dst, src, std::vector<uint8_t>(src, src + bytes)};
    peers[peer].queues[qp].push_back(copy);
    peers[peer].checks.push_back(copy);
    events.push_back("post:" + std::to_string(peer) + ":" + std::to_string(qp));
    uint32_t inFlight = 0;
    for (uint32_t p = 0; p < kWorld; ++p) inFlight += InFlight(p);
    inFlightPeak = std::max(inFlightPeak, inFlight);
    assert(inFlight <= 2);
    // No bytes become visible until quiet drains this exact QP.
    assert(std::memcmp(dst, src, bytes) != 0);
    mteDrained = false;
}

void Quiet(uint32_t peer, uint32_t qp)
{
    events.push_back("quiet:" + std::to_string(peer) + ":" + std::to_string(qp));
    for (const auto& copy : peers[peer].queues[qp]) {
        // An early producer overwrite would change the queued source.
        assert(std::equal(copy.expected.begin(), copy.expected.end(), copy.src));
        std::memcpy(copy.dst, copy.src, copy.expected.size());
    }
    peers[peer].queues[qp].clear();
    mteDrained = false;
}

void MteQuiet() { mteDrained = true; }

void Signal(int32_t* dst, int32_t value, int op, uint32_t peer)
{
    auto& p = peers[peer];
    assert(op == ACLSHMEM_SIGNAL_ADD && value == 1 && mteDrained);
    assert(p.needsAck && !InFlight(peer));
    for (const auto& copy : p.checks)
        assert(std::equal(copy.expected.begin(), copy.expected.end(), copy.dst));
    p.checks.clear();
    p.needsAck = false;
    ++p.ack[slot];
    *dst += value;
    events.push_back("ack:" + std::to_string(peer));
}

void Get(uint32_t peer, uint32_t rows, uint32_t offset = 0)
{
    assert(offset + rows * 8 <= peers[peer].source[slot].size());
    StripedGetRows(peers[peer].output[slot].data() + offset,
                   peers[peer].source[slot].data() + offset, rows, 8, peer);
}

void NormalAck(uint32_t peer)
{
    aclshmemx_mte_quiet();
    aclshmemx_signal_op(&complete, 1, ACLSHMEM_SIGNAL_ADD, peer);
}

size_t Event(const std::string& event)
{
    auto it = std::find(events.begin(), events.end(), event);
    assert(it != events.end());
    return static_cast<size_t>(it - events.begin());
}
}  // namespace Mock

static void CheckReadyPair(uint32_t rows)
{
    Mock::Reset();
    Mock::Begin(8, 0);
    Mock::Begin(9, 0);
    TerminalGetPair pair(128);
    const CompleteTerminalGet finish{&Mock::complete};
    Mock::Get(8, rows);
    assert(Mock::peers[8].queues[0].front().expected.size() == (rows - rows / 4) * 8);
    assert(Mock::peers[8].queues[1].empty() == (rows / 4 == 0));
    if (rows / 4 != 0) assert(Mock::peers[8].queues[1].front().expected.size() == (rows / 4) * 8);
    assert(pair.AfterPost(8, true, true, finish));
    assert(pair.ReadinessTarget(1, 7) == 0);
    assert(Mock::InFlight(8) && Mock::complete == 0);
    Mock::Get(9, rows);
    assert(!pair.AfterPost(9, true, false, finish));
    // First ACK follows both first-peer QPs, while peer 9 is still in flight.
    assert(!pair.HasPending() && !Mock::InFlight(8) && Mock::InFlight(9));
    assert(Mock::peers[8].ack[0] == 1 && Mock::peers[9].ack[0] == 0);
    FinishStripedPeer(9);
    Mock::NormalAck(9);
    pair.Drain(finish);  // Idempotent empty drain must not ACK again.
    assert(Mock::complete == 2 && Mock::inFlightPeak == 2);
    assert(Mock::Event("post:9:0") < Mock::Event("quiet:8:0"));
    assert(Mock::Event("quiet:8:1") < Mock::Event("ack:8"));
    assert(Mock::Event("quiet:9:1") < Mock::Event("ack:9"));
}

static void CheckNotReadyAndPartial()
{
    Mock::Reset();
    Mock::Begin(8, 0);
    Mock::Begin(9, 0);
    TerminalGetPair pair(128);
    const CompleteTerminalGet finish{&Mock::complete};
    Mock::Get(8, 4);
    assert(pair.AfterPost(8, true, true, finish));
    // A not-ready second peer must be probed with 0 then first fully retired.
    assert(pair.ReadinessTarget(1, 5) == 0);
    pair.Drain(finish);
    assert(Mock::peers[8].ack[0] == 1 && !Mock::InFlight(8));
    assert(pair.ReadinessTarget(1, 5) == 5);
    Mock::Get(9, 4);
    assert(!pair.AfterPost(9, false, true, finish));
    FinishStripedPeer(9);
    assert(Mock::peers[9].ack[0] == 0);  // Nonterminal prefix releases no stage.
    Mock::Get(9, 7, 32);
    assert(!pair.AfterPost(9, true, false, finish));
    FinishStripedPeer(9);
    Mock::NormalAck(9);
    assert(Mock::Event("ack:8") < Mock::Event("post:9:0"));
    assert(Mock::complete == 2 && Mock::inFlightPeak == 1);
}

static void CheckSecondPeerPartial()
{
    Mock::Reset();
    Mock::Begin(8, 0);
    Mock::Begin(9, 0);
    TerminalGetPair pair(128);
    const CompleteTerminalGet finish{&Mock::complete};
    Mock::Get(8, 7);
    assert(pair.AfterPost(8, true, true, finish));
    Mock::Get(9, 4);
    assert(!pair.AfterPost(9, false, false, finish));
    assert(Mock::peers[8].ack[0] == 1 && Mock::InFlight(9));
    FinishStripedPeer(9);
    assert(Mock::peers[9].ack[0] == 0 && Mock::peers[9].needsAck);
    pair.Drain(finish);
    Mock::Get(9, 7, 32);
    assert(!pair.AfterPost(9, true, false, finish));
    FinishStripedPeer(9);
    Mock::NormalAck(9);
    assert(Mock::complete == 2 && Mock::inFlightPeak == 2);
}

static void CheckZeroAndLocal()
{
    Mock::Reset();
    const CompleteTerminalGet finish{&Mock::complete};
    TerminalGetPair pair(128);
    Mock::Begin(8, 0);
    Mock::Begin(9, 0);
    Mock::Get(8, 4);
    assert(pair.AfterPost(8, true, true, finish));
    // Empty terminal transfer follows the original no-GET completion path.
    Mock::NormalAck(9);
    pair.Drain(finish);
    assert(Mock::complete == 2 && Mock::inFlightPeak == 1);
    for (uint32_t peer : {0U, 1U}) {
        Mock::Begin(peer, 0);
        assert(!UseStripedPeer(0, peer, 8));
        std::copy(Mock::peers[peer].source[0].begin(), Mock::peers[peer].source[0].end(),
                  Mock::peers[peer].output[0].begin());
        Mock::NormalAck(peer);
    }
    assert(!UseStripedPeer(0, 8, 0));
    assert(Mock::complete == 4);
}

static void CheckDynamicLanesAndStageReuse()
{
    for (uint32_t world : {32U, 64U, 128U}) {
        for (uint32_t cores : {1U, 24U, 32U, 36U, 80U}) {
            for (uint32_t rank : {0U, 7U, world - 1}) {
                for (uint32_t core = 0; core < cores; ++core) {
                    const LanePlan lane(world, rank, cores, core, 1, 1, true);
                    if (lane.peers == 0) continue;
                    Mock::Reset();
                    const CompleteTerminalGet finish{&Mock::complete};
                    for (uint32_t round = 0; round < 6; ++round) {
                        for (uint32_t i = 0; i < lane.peers; ++i) Mock::Begin(lane.Peer(i), round);
                        TerminalGetPair pair(world);
                        uint32_t active = lane.peers;
                        for (uint32_t i = 0; i < lane.peers; ++i) {
                            const uint32_t peer = lane.Peer(i);
                            assert(pair.ReadinessTarget(active, 3) == (active == 1 && !pair.HasPending() ? 3 : 0));
                            if (UseStripedPeer(rank, peer, 8)) {
                                Mock::Get(peer, (i + round) % 7 + 1);
                                const bool nextCross = i + 1 < lane.peers && UseStripedPeer(rank, lane.Peer(i + 1), 8);
                                if (pair.AfterPost(peer, true, nextCross, finish)) {
                                    --active;
                                    continue;
                                }
                                FinishStripedPeer(peer);
                            } else {
                                std::copy(Mock::peers[peer].source[Mock::slot].begin(), Mock::peers[peer].source[Mock::slot].end(),
                                          Mock::peers[peer].output[Mock::slot].begin());
                            }
                            Mock::NormalAck(peer);
                            --active;
                        }
                        pair.Drain(finish);
                        assert(active == 0 && Mock::complete == static_cast<int32_t>((round + 1) * lane.peers));
                        for (uint32_t i = 0; i < lane.peers; ++i) {
                            assert(!Mock::InFlight(lane.Peer(i)));
                            assert(!Mock::peers[lane.Peer(i)].needsAck);
                        }
                    }
                }
            }
        }
    }
}

int main()
{
    for (uint32_t rows : {1U, 3U, 4U, 7U}) CheckReadyPair(rows);
    CheckNotReadyAndPartial();
    CheckSecondPeerPartial();
    CheckZeroAndLocal();
    CheckDynamicLanesAndStageReuse();
}
