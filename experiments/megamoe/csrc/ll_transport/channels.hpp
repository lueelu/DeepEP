// Adapted from DeepGEMM-Ascend-public 2b14c07, csrc/backends/urma.hpp.
// Copyright (c) 2026 DeepSeek. MIT license, see LICENSE.
#pragma once

#include "window.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <set>
#include <thread>

#include <hcomm/hcomm_channel.h>
#include <hcomm/hcomm_res.h>

namespace deepep::megamoe::ll {

#define DEEPEP_LL_CHECK(call)                                               \
    do {                                                                    \
        const int ll_result = static_cast<int>(call);                       \
        TORCH_CHECK(ll_result == 0, #call, " failed with code ", ll_result); \
    } while (false)

inline void validate_hosts(const std::vector<uint32_t>& hosts)
{
    TORCH_CHECK(hosts.size() == kRanks, "EP64 LL needs one host id per rank");
    std::map<uint32_t, uint32_t> counts;
    for (auto id : hosts) ++counts[id];
    TORCH_CHECK(counts.size() == kRanks / kLocalRanks, "EP64 LL expects eight hosts");
    for (auto [host, count] : counts)
        TORCH_CHECK(count == kLocalRanks, "EP64 LL expects eight ranks on host ", host);
}

// One 6-port and one 2-port UBC_CTP plane. Per plane the first 32 channels
// also serve as independent SQ owners. Every owner can write all 56 peers.
class CtpChannels {
    struct Bootstrap {
        EndpointDesc descriptor{};
        uint32_t port = 0;
    };
    using PlaneInfo = std::array<Bootstrap, kPlanes>;
    std::array<EndpointHandle, kPlanes> endpoints_{};
    std::array<HcommMemHandle, kPlanes> memories_{};
    std::array<ChannelHandle, kPlanes * kRemoteRanks> channels_{};
    std::array<std::string, kPlanes * kRemoteRanks> names_;
    void* table_ = nullptr;

    void wait_ready()
    {
        std::array<int32_t, kPlanes * kRemoteRanks> status{};
        status.fill(1);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
        while (true) {
            const auto rc = HcommChannelGetStatus(channels_.data(), channels_.size(), status.data());
            if (rc != HCCL_E_AGAIN) {
                DEEPEP_LL_CHECK(rc);
                bool ready = true;
                for (uint32_t i = 0; i < status.size(); ++i) {
                    TORCH_CHECK(status[i] == 0 || status[i] == 1, "EP64 LL CTP channel ", i, " status ", status[i]);
                    ready &= status[i] == 0;
                }
                if (ready) return;
            }
            TORCH_CHECK(std::chrono::steady_clock::now() < deadline, "EP64 LL CTP channel setup timed out");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

public:
    CtpChannels() = default;
    CtpChannels(const CtpChannels&) = delete;
    CtpChannels& operator=(const CtpChannels&) = delete;

    // Call on a fully constructed owner to unwind partial endpoint/channel
    // creation on failure. The host id vector must agree across all ranks.
    void connect(const Window& window, const std::vector<uint32_t>& hosts)
    {
        const auto rank = window.rank;
        uint32_t* layers = nullptr;
        uint32_t n = 0;
        DEEPEP_LL_CHECK(HcclRankGraphGetLayers(window.comm, &layers, &n));
        TORCH_CHECK(layers && n > 1, "EP64 LL requires UBC_CTP layer 1");
        const uint32_t layer = layers[1];
        PlaneInfo local{};
        std::vector<uint32_t> peers;
        for (uint32_t peer = 0; peer < kRanks; ++peer) {
            if (hosts[peer] == hosts[rank]) continue;
            CommLink* links = nullptr;
            uint32_t num_links = 0;
            DEEPEP_LL_CHECK(HcclRankGraphGetLinks(window.comm, layer, rank, peer, &links, &num_links));
            for (uint32_t lane = 0; lane < kPlanes; ++lane) {
                const uint32_t width = lane == 0 ? 6 : 2;
                uint32_t i = 0;
                for (; i < num_links; ++i) {
                    if (links[i].linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP) continue;
                    EndpointAttrBwCoeff value = 0;
                    DEEPEP_LL_CHECK(HcclRankGraphGetEndpointInfo(window.comm, rank, &links[i].srcEndpointDesc,
                                                               ENDPOINT_ATTR_BW_COEFF, sizeof(value), &value));
                    if (value == width) break;
                }
                TORCH_CHECK(i < num_links, "Missing ", width, "-port CTP link from ", rank, " to ", peer);
                auto& ep = local[lane].descriptor;
                const auto& candidate = links[i].srcEndpointDesc;
                if (peers.empty()) ep = candidate;
                TORCH_CHECK(candidate.protocol == ep.protocol && candidate.commAddr.type == ep.commAddr.type &&
                                std::memcmp(candidate.commAddr.raws, ep.commAddr.raws, sizeof(ep.commAddr.raws)) == 0 &&
                                candidate.loc.locType == ep.loc.locType &&
                                std::memcmp(candidate.loc.raws, ep.loc.raws, sizeof(ep.loc.raws)) == 0,
                            "Inconsistent CTP endpoint for lane ", lane, " peer ", peer);
            }
            peers.push_back(peer);
        }
        TORCH_CHECK(peers.size() == kRemoteRanks, "Expected 56 remote EP64 LL peers");
        for (uint32_t lane = 0; lane < kPlanes; ++lane) {
            DEEPEP_LL_CHECK(HcommEndpointCreate(&local[lane].descriptor, &endpoints_[lane]));
            CommMem region{};
            region.type = COMM_MEM_TYPE_DEVICE;
            region.addr = window.base;
            region.size = window.bytes;
            DEEPEP_LL_CHECK(HcommMemReg(endpoints_[lane], window.tag.c_str(), &region, &memories_[lane]));
            DEEPEP_LL_CHECK(HcommEndpointGetListenPort(endpoints_[lane], &local[lane].port));
            TORCH_CHECK(local[lane].port > 0 && local[lane].port <= UINT16_MAX, "Invalid CTP listen port");
        }

        // Exchange locally selected addresses for both planes. Peer graphs
        // do not necessarily enumerate their links in the same order.
        const auto remote = HostExchange<PlaneInfo>(window.comm).gather(local);
        for (uint32_t lane = 0; lane < kPlanes; ++lane) {
            std::array<HcommChannelDesc, kRemoteRanks> desc{};
            DEEPEP_LL_CHECK(HcommChannelDescInit(desc.data(), desc.size()));
            for (uint32_t i = 0; i < kRemoteRanks; ++i) {
                const auto peer = peers[i];
                auto& name = names_[lane * kRemoteRanks + i];
                name = window.tag + "/" + std::to_string(std::min(rank, peer)) + "-" +
                       std::to_string(std::max(rank, peer)) + "/lane" + std::to_string(lane);
                TORCH_CHECK(name.size() <= HCOMM_CHANNEL_NAME_MAX_LEN, "CTP channel name too long");
                auto& d = desc[i];
                d.remoteEndpoint = remote[peer][lane].descriptor;
                d.notifyNum = 3;
                d.memHandles = &memories_[lane];
                d.memHandleNum = 1;
                d.role = rank < peer ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
                d.port = rank < peer ? local[lane].port : remote[peer][lane].port;
                d.channelName = name.c_str();
            }
            DEEPEP_LL_CHECK(HcommChannelCreate(endpoints_[lane], COMM_ENGINE_AIV, desc.data(), desc.size(),
                                               channels_.data() + lane * kRemoteRanks));
        }
        wait_ready();

        // Device ABI per plane: [32 distinct SQ handles][64 rank handles].
        // Null entries for this host select the mapped MTE path on device.
        static_assert(sizeof(ChannelHandle) == sizeof(uint64_t));
        std::array<ChannelHandle, kPlanes * (kOwners + kRanks)> table{};
        for (uint32_t lane = 0; lane < kPlanes; ++lane) {
            auto* first = channels_.data() + lane * kRemoteRanks;
            auto* row = table.data() + lane * (kOwners + kRanks);
            std::copy_n(first, kOwners, row);
            TORCH_CHECK(std::set<ChannelHandle>(row, row + kOwners).size() == kOwners, "Duplicate LL SQ owner");
            for (uint32_t i = 0; i < kRemoteRanks; ++i) {
                TORCH_CHECK(first[i] != ChannelHandle{}, "Null CTP channel for rank ", peers[i]);
                row[kOwners + peers[i]] = first[i];
            }
        }
        DEEPEP_LL_CHECK(aclrtMalloc(&table_, sizeof(table), ACL_MEM_MALLOC_HUGE_FIRST));
        DEEPEP_LL_CHECK(aclrtMemcpy(table_, sizeof(table), table.data(), sizeof(table), ACL_MEMCPY_HOST_TO_DEVICE));
    }

    uint64_t address() const noexcept { return reinterpret_cast<uint64_t>(table_); }

    ~CtpChannels()
    {
        if (table_) aclrtFree(table_);
        for (uint32_t lane = 0; lane < kPlanes; ++lane) {
            auto* first = channels_.data() + lane * kRemoteRanks;
            auto* last = std::remove(first, first + kRemoteRanks, ChannelHandle{});
            if (last != first) HcommChannelDestroy(first, static_cast<uint32_t>(last - first));
            if (memories_[lane]) HcommMemUnreg(endpoints_[lane], memories_[lane]);
            if (endpoints_[lane]) HcommEndpointDestroy(endpoints_[lane]);
        }
    }
};

#undef DEEPEP_LL_CHECK

}  // namespace deepep::megamoe::ll
