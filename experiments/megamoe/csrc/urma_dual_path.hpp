// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <acl/acl.h>
#include <hccl/hccl_types.h>
#include <hcomm/hcomm_channel.h>
#include <hcomm/hcomm_res.h>
#include <pybind11/pybind11.h>
#include "shmem.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace deepep::megamoe {

struct DirectUrmaContext {
    struct LocalEndpoint {
        EndpointDesc descriptor{};
        EndpointHandle handle = nullptr;
        HcommMemHandle memory = nullptr;
        uint32_t port = 0;
    };

    struct EidBytes {
        uint8_t bytes[COMM_ADDR_EID_LEN]{};
    };

    static constexpr uint32_t kMaxMeshNeighbors = 64U;
    struct PeerProbe {
        uint32_t ok = 0;
        int32_t localId = -1;
        uint32_t neighborCount = 0;
        int32_t neighbors[kMaxMeshNeighbors]{};
    };

    struct PeerTarget {
        EndpointDesc descriptor{};
        uint32_t port = 0;
        EndpointDesc meshDescriptor{};
        uint32_t meshPort = 0;
    };

    uint32_t rank = 0;
    uint32_t world = 0;
    bool use_clos = false;
    std::vector<LocalEndpoint> endpoints;
    std::vector<ChannelHandle> channels;
    std::vector<std::string> names;
    void* dev_table = nullptr;
    uint32_t refs = 0;

    ~DirectUrmaContext() = default;

    void Destroy() noexcept
    {
        if (!channels.empty()) {
            if (endpoints.size() <= 1U) {
                bool anyValid = false;
                for (ChannelHandle ch : channels) {
                    anyValid |= (ch != 0U);
                }
                if (anyValid) {
                    HcommChannelDestroy(channels.data(), static_cast<uint32_t>(channels.size()));
                }
            } else {
                for (ChannelHandle ch : channels) {
                    if (ch != 0U) {
                        HcommChannelDestroy(&ch, 1U);
                    }
                }
            }
            channels.clear();
        }
        names.clear();
        for (auto& ep : endpoints) {
            if (ep.memory != nullptr && ep.handle != nullptr) {
                HcommMemUnreg(ep.handle, ep.memory);
                ep.memory = nullptr;
            }
            if (ep.handle != nullptr) {
                HcommEndpointDestroy(ep.handle);
                ep.handle = nullptr;
            }
        }
        endpoints.clear();
        if (dev_table != nullptr) {
            aclrtFree(dev_table);
            dev_table = nullptr;
        }
    }

    static bool ParseHexEid(const std::string& hex, EidBytes& out)
    {
        if (hex.size() != COMM_ADDR_EID_LEN * 2U) return false;
        auto hexVal = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        for (size_t i = 0; i < COMM_ADDR_EID_LEN; ++i) {
            const int hi = hexVal(hex[2U * i]);
            const int lo = hexVal(hex[2U * i + 1U]);
            if (hi < 0 || lo < 0) return false;
            out.bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        return true;
    }

    // Restrict Direct-WQE HcommChannel link building strictly to POD (mesh_clos + board 3/7):
    // - Default (useClos=false): resolve per-peer intra-node FullMesh (1DMESH PEER2PEER) UBC_CTP
    //   EndpointDescs so cross-node CLOS ports remain untouched while preserving Direct-WQE +
    //   batched doorbell + 16-CV gmm2Output ring reuse.
    // - DEEPEP_MEGAMOE_URMA_CLOS=1 (useClos=true): resolve the widest 6-port CLOS UBC_CTP
    //   EndpointDesc for higher multi-port aggregated bandwidth.
    // Non-POD products (e.g. UBX board 0x44) or ranks without full pairwise Mesh reachability
    // fall back collectively to standard aclshmem transport.
    static bool ProbeLocalPodTopology(bool useClos, int32_t& outLocalId, EndpointDesc& outClosDesc,
                                      std::unordered_map<int32_t, EndpointDesc>& outMeshDescs,
                                      bool alsoProbeMesh = false)
    {
        outLocalId = -1;
        outMeshDescs.clear();
        if (!Py_IsInitialized()) return false;

        int32_t devId = 0;
        if (aclrtGetDevice(&devId) != ACL_SUCCESS) return false;
        uint32_t descNum = 0;
        if (HcommEndpointGetDescNum(devId, &descNum) != 0 || descNum == 0U) return false;
        std::vector<EndpointDesc> descs(descNum);
        EndpointDescInit(descs.data(), descNum);
        if (HcommEndpointGetDescs(devId, &descNum, descs.data()) != 0) return false;

        auto findHcommDesc = [&](const EidBytes& targetEid, EndpointDesc& outDesc) -> bool {
            for (uint32_t i = 0U; i < descNum; ++i) {
                if (descs[i].protocol == COMM_PROTOCOL_UBC_CTP && descs[i].commAddr.type == COMM_ADDR_TYPE_EID &&
                    std::memcmp(descs[i].commAddr.eid, targetEid.bytes, COMM_ADDR_EID_LEN) == 0) {
                    outDesc = descs[i];
                    return true;
                }
            }
            return false;
        };

        try {
            pybind11::gil_scoped_acquire gil;
            auto machine = pybind11::module_::import("deep_ep._machine");
            const int32_t phys = machine.attr("physical_device")().cast<int32_t>();
            const uint32_t board = machine.attr("board_id")(phys).cast<uint32_t>();
            if (board != 3U && board != 7U) return false;
            auto info = machine.attr("detect_physical")(phys);
            if (info["machine_type"].cast<std::string>() != "mesh_clos") return false;

            auto rootTuple = machine.attr("read_json")("/etc/hccl_rootinfo.json");
            auto root = rootTuple.cast<pybind11::tuple>()[0];
            const std::string physStr = std::to_string(phys);

            pybind11::object rankEntry = pybind11::none();
            uint32_t matches = 0U;
            for (auto r : root["rank_list"]) {
                if (pybind11::str(r["device_id"]).cast<std::string>() == physStr) {
                    rankEntry = pybind11::reinterpret_borrow<pybind11::object>(r);
                    ++matches;
                }
            }
            if (matches != 1U || rankEntry.is_none()) return false;
            outLocalId = std::stoi(pybind11::str(rankEntry["local_id"]).cast<std::string>());

            if (useClos) {
                std::string bestHex;
                size_t bestPorts = 0;
                for (auto level : rankEntry["level_list"]) {
                    if (pybind11::str(level["net_type"]).cast<std::string>() != "CLOS") continue;
                    for (auto ep : level["rank_addr_list"]) {
                        if (pybind11::str(ep["addr_type"]).cast<std::string>() != "EID") continue;
                        size_t validPorts = 0;
                        for (auto pObj : ep["ports"]) {
                            if (pybind11::str(pObj).cast<std::string>() != "d2h") ++validPorts;
                        }
                        if (validPorts > bestPorts) {
                            bestPorts = validPorts;
                            bestHex = pybind11::str(ep["addr"]).cast<std::string>();
                        }
                    }
                }
                EidBytes closEid{};
                if (bestPorts == 0U || !ParseHexEid(bestHex, closEid)) return false;
                if (!findHcommDesc(closEid, outClosDesc)) return false;
                if (!alsoProbeMesh) return true;
            }

            std::unordered_map<std::string, EidBytes> portToEid;
            for (auto level : rankEntry["level_list"]) {
                const std::string netType = pybind11::str(level["net_type"]).cast<std::string>();
                if (netType != "MESH" && netType != "TOPO_FILE_DESC") continue;
                for (auto ep : level["rank_addr_list"]) {
                    if (pybind11::str(ep["addr_type"]).cast<std::string>() != "EID") continue;
                    EidBytes eid{};
                    if (!ParseHexEid(pybind11::str(ep["addr"]).cast<std::string>(), eid)) continue;
                    for (auto pObj : ep["ports"]) {
                        const std::string pName = pybind11::str(pObj).cast<std::string>();
                        if (pName != "d2h") {
                            portToEid[pName] = eid;
                        }
                    }
                }
            }
            if (portToEid.empty()) return false;

            auto topoTuple = machine.attr("read_json")(root["topo_file_path"]);
            auto topo = topoTuple.cast<pybind11::tuple>()[0];
            for (auto eObj : topo["edge_list"]) {
                auto e = pybind11::reinterpret_borrow<pybind11::dict>(eObj);
                if (!e.contains("local_a") || !e.contains("local_b")) continue;
                if (e.contains("topo_type") && pybind11::str(e["topo_type"]).cast<std::string>() == "CLOS") {
                    continue;
                }
                if (e.contains("link_type") && pybind11::str(e["link_type"]).cast<std::string>() != "PEER2PEER") {
                    continue;
                }
                if (e.contains("protocols")) {
                    bool supportsUbCtp = false;
                    for (auto protoObj : e["protocols"]) {
                        const std::string proto = pybind11::str(protoObj).cast<std::string>();
                        if (proto == "UB_CTP" || proto == "UBC_CTP") {
                            supportsUbCtp = true;
                            break;
                        }
                    }
                    if (!supportsUbCtp) continue;
                }
                const int32_t la = std::stoi(pybind11::str(e["local_a"]).cast<std::string>());
                const int32_t lb = std::stoi(pybind11::str(e["local_b"]).cast<std::string>());
                if ((la == outLocalId) == (lb == outLocalId)) continue;
                const int32_t peerLocalId = (la == outLocalId) ? lb : la;
                auto myPorts = (la == outLocalId) ? e["local_a_ports"] : e["local_b_ports"];
                for (auto pObj : myPorts) {
                    const std::string pName = pybind11::str(pObj).cast<std::string>();
                    auto it = portToEid.find(pName);
                    if (it == portToEid.end()) continue;
                    EndpointDesc matched{};
                    EndpointDescInit(&matched, 1U);
                    if (findHcommDesc(it->second, matched)) {
                        outMeshDescs[peerLocalId] = matched;
                        break;
                    }
                }
            }
            return !outMeshDescs.empty();
        } catch (...) {
            return false;
        }
    }

    static void CheckHcomm(int rc, const char* op)
    {
        if (rc != 0) {
            throw std::runtime_error(std::string("DirectUrma ") + op + " failed: rc=" + std::to_string(rc));
        }
    }

    static void CheckAcl(aclError rc, const char* op)
    {
        if (rc != ACL_SUCCESS) {
            throw std::runtime_error(std::string("DirectUrma ") + op + " failed: acl=" + std::to_string(int(rc)));
        }
    }

    static bool HasNeighbor(const PeerProbe& probe, int32_t peerLocalId) noexcept
    {
        const uint32_t count = std::min<uint32_t>(probe.neighborCount, kMaxMeshNeighbors);
        for (uint32_t i = 0U; i < count; ++i) {
            if (probe.neighbors[i] == peerLocalId) return true;
        }
        return false;
    }

    void Init(uint32_t r, uint32_t w, uint64_t symmetric_address, uint64_t symmetric_bytes, bool clos_mode)
    {
        rank = r;
        world = w;
        use_clos = clos_mode;
        if (world <= 1U || symmetric_bytes < sizeof(PeerProbe)) return;

        const bool wantHybrid = use_clos && (world == 4U || world == 8U);
        int32_t localId = -1;
        EndpointDesc closDesc{};
        EndpointDescInit(&closDesc, 1U);
        std::unordered_map<int32_t, EndpointDesc> meshDescs;
        const bool probeOk = ProbeLocalPodTopology(use_clos, localId, closDesc, meshDescs, wantHybrid);

        PeerProbe localProbe{};
        if (probeOk && (use_clos || meshDescs.size() <= kMaxMeshNeighbors)) {
            localProbe.ok = 1U;
            localProbe.localId = localId;
            if ((!use_clos || wantHybrid) && meshDescs.size() <= kMaxMeshNeighbors) {
                uint32_t idx = 0U;
                for (const auto& kv : meshDescs) {
                    localProbe.neighbors[idx++] = kv.first;
                }
                localProbe.neighborCount = idx;
            }
        }

        aclrtStream stream = nullptr;
        CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

        try {
            constexpr size_t kProbeBytes = sizeof(PeerProbe);
            PeerProbe savedProbe{};
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "barrier0");

            CheckAcl(aclrtMemcpy(&savedProbe, kProbeBytes, reinterpret_cast<void*>(symmetric_address), kProbeBytes,
                                 ACL_MEMCPY_DEVICE_TO_HOST),
                     "save_probe");
            CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kProbeBytes, &localProbe, kProbeBytes,
                                 ACL_MEMCPY_HOST_TO_DEVICE),
                     "put_probe");
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "barrier1");

            std::vector<PeerProbe> probes(world);
            bool allPeersReady = true;
            for (uint32_t p = 0U; p < world; ++p) {
                void* peer_sym = aclshmem_ptr(reinterpret_cast<void*>(symmetric_address), static_cast<int32_t>(p));
                if (peer_sym == nullptr) {
                    allPeersReady = false;
                    break;
                }
                CheckAcl(aclrtMemcpy(&probes[p], kProbeBytes, peer_sym, kProbeBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                         "get_probe");
                if (probes[p].ok == 0U) {
                    allPeersReady = false;
                }
            }
            bool hybridClosMesh = wantHybrid && allPeersReady;
            if (allPeersReady && (!use_clos || hybridClosMesh)) {
                bool meshReachable = true;
                for (uint32_t a = 0U; a < world && meshReachable; ++a) {
                    for (uint32_t b = 0U; b < world; ++b) {
                        if (a == b) continue;
                        if (probes[a].localId == probes[b].localId || !HasNeighbor(probes[a], probes[b].localId)) {
                            meshReachable = false;
                            break;
                        }
                    }
                }
                if (!use_clos) {
                    allPeersReady = meshReachable;
                } else {
                    hybridClosMesh = meshReachable;
                }
            }
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "barrier2");

            CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kProbeBytes, &savedProbe, kProbeBytes,
                                 ACL_MEMCPY_HOST_TO_DEVICE),
                     "restore_probe");
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "barrier3");

            if (!allPeersReady) {
                aclrtDestroyStream(stream);
                stream = nullptr;
                return;
            }

            auto addEndpoint = [&](const EndpointDesc& want) -> uint32_t {
                for (uint32_t idx = 0U; idx < static_cast<uint32_t>(endpoints.size()); ++idx) {
                    if (std::memcmp(endpoints[idx].descriptor.commAddr.eid, want.commAddr.eid, COMM_ADDR_EID_LEN) ==
                        0) {
                        return idx;
                    }
                }
                LocalEndpoint ep{};
                ep.descriptor = want;
                endpoints.push_back(ep);
                return static_cast<uint32_t>(endpoints.size() - 1U);
            };

            std::vector<uint32_t> peerEndpointIdx(world, 0U);
            std::vector<uint32_t> peerMeshEndpointIdx(world, 0U);
            for (uint32_t p = 0U; p < world; ++p) {
                if (p == rank) continue;
                const EndpointDesc& want = use_clos ? closDesc : meshDescs.at(probes[p].localId);
                peerEndpointIdx[p] = addEndpoint(want);
                if (hybridClosMesh) {
                    peerMeshEndpointIdx[p] = addEndpoint(meshDescs.at(probes[p].localId));
                } else {
                    peerMeshEndpointIdx[p] = peerEndpointIdx[p];
                }
            }

            CommMem region{};
            region.type = COMM_MEM_TYPE_DEVICE;
            region.addr = reinterpret_cast<void*>(symmetric_address);
            region.size = symmetric_bytes;
            for (uint32_t idx = 0U; idx < static_cast<uint32_t>(endpoints.size()); ++idx) {
                auto& ep = endpoints[idx];
                CheckHcomm(static_cast<int>(HcommEndpointCreate(&ep.descriptor, &ep.handle)), "HcommEndpointCreate");
                const std::string memTag = "mm_du_w" + std::to_string(idx);
                CheckHcomm(static_cast<int>(HcommMemReg(ep.handle, memTag.c_str(), &region, &ep.memory)),
                           "HcommMemReg");
                CheckHcomm(static_cast<int>(HcommEndpointGetListenPort(ep.handle, &ep.port)),
                           "HcommEndpointGetListenPort");
            }

            const size_t kBootBytes = static_cast<size_t>(world) * sizeof(PeerTarget);
            if (kBootBytes > symmetric_bytes) {
                throw std::runtime_error("DirectUrma: symmetric buffer too small for bootstrap");
            }
            std::vector<PeerTarget> localTargets(world);
            for (uint32_t p = 0U; p < world; ++p) {
                if (p == rank) continue;
                const auto& ep = endpoints[peerEndpointIdx[p]];
                localTargets[p].descriptor = ep.descriptor;
                localTargets[p].port = ep.port;
                const auto& mep = endpoints[peerMeshEndpointIdx[p]];
                localTargets[p].meshDescriptor = mep.descriptor;
                localTargets[p].meshPort = mep.port;
            }

            std::vector<PeerTarget> remoteForMe(world);
            std::vector<uint8_t> savedBoot(kBootBytes, 0);
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier0");
            CheckAcl(aclrtMemcpy(savedBoot.data(), kBootBytes, reinterpret_cast<void*>(symmetric_address), kBootBytes,
                                 ACL_MEMCPY_DEVICE_TO_HOST),
                     "save_boot_sym");
            CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kBootBytes, localTargets.data(),
                                 kBootBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                     "put_boot_sym");
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier1");
            for (uint32_t p = 0U; p < world; ++p) {
                if (p == rank) continue;
                void* peer_sym = aclshmem_ptr(reinterpret_cast<void*>(symmetric_address), static_cast<int32_t>(p));
                if (peer_sym == nullptr) {
                    throw std::runtime_error("DirectUrma: aclshmem_ptr(peer) returned null");
                }
                auto* peerSlot = static_cast<uint8_t*>(peer_sym) + static_cast<size_t>(rank) * sizeof(PeerTarget);
                CheckAcl(aclrtMemcpy(&remoteForMe[p], sizeof(PeerTarget), peerSlot, sizeof(PeerTarget),
                                     ACL_MEMCPY_DEVICE_TO_HOST),
                         "get_boot_sym");
            }
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier2");
            CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kBootBytes, savedBoot.data(), kBootBytes,
                                 ACL_MEMCPY_HOST_TO_DEVICE),
                     "restore_boot_sym");
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier3");
            aclrtDestroyStream(stream);
            stream = nullptr;

            std::vector<uint32_t> peerRanks;
            peerRanks.reserve(world - 1U);
            for (uint32_t p = 0U; p < world; ++p) {
                if (p != rank) peerRanks.push_back(p);
            }
            const uint32_t numPeers = static_cast<uint32_t>(peerRanks.size());
            uint32_t qpsPerPeer = 1U;
            if (hybridClosMesh) {
                // Default 4 QPs/peer when CLOS=1 (2 QPs on 6-port CLOS + 2 QPs on 7-port FullMesh).
                // When CLOS=0 (FullMesh-only), keep 1 QP/peer (no artificial CLOS split).
                qpsPerPeer = 4U;
                if (const char* rawQps = std::getenv("DEEPEP_MEGAMOE_URMA_QPS_PER_PEER")) {
                    if (*rawQps != '\0') {
                        const unsigned long v = std::strtoul(rawQps, nullptr, 10);
                        if (v == 1UL || v == 2UL || v == 4UL) {
                            qpsPerPeer = static_cast<uint32_t>(v);
                        }
                    }
                }
            }
            const uint32_t totalChannels = numPeers * qpsPerPeer;
            channels.assign(totalChannels, 0U);
            names.resize(totalChannels);
            std::vector<HcommChannelDesc> descs(totalChannels);
            CheckHcomm(static_cast<int>(HcommChannelDescInit(descs.data(), totalChannels)), "HcommChannelDescInit");
            for (uint32_t q = 0U; q < qpsPerPeer; ++q) {
                const std::string prefix = (q == 0U) ? "mm_du/" : ("mm_du_q" + std::to_string(q) + "/");
                // Interleave 6-port CLOS (q=0,2) and FullMesh P2P (q=1,3) so 4 QPs split 2:2 across planes.
                const bool useMeshForQp = hybridClosMesh && ((q & 1U) != 0U);
                for (uint32_t ps = 0U; ps < numPeers; ++ps) {
                    const uint32_t chIdx = q * numPeers + ps;
                    const uint32_t p = peerRanks[ps];
                    auto& ep = endpoints[useMeshForQp ? peerMeshEndpointIdx[p] : peerEndpointIdx[p]];
                    names[chIdx] = prefix + std::to_string(std::min(rank, p)) + "-" + std::to_string(std::max(rank, p));
                    auto& d = descs[chIdx];
                    d.remoteEndpoint = useMeshForQp ? remoteForMe[p].meshDescriptor : remoteForMe[p].descriptor;
                    d.notifyNum = 3;
                    d.memHandles = &ep.memory;
                    d.memHandleNum = 1;
                    d.role = rank < p ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
                    const uint32_t peerPort = useMeshForQp ? remoteForMe[p].meshPort : remoteForMe[p].port;
                    d.port = rank < p ? ep.port : peerPort;
                    d.channelName = names[chIdx].c_str();
                }
            }

            if (endpoints.size() == 1U) {
                CheckHcomm(static_cast<int>(HcommChannelCreate(endpoints[0].handle, COMM_ENGINE_AIV, descs.data(),
                                                               totalChannels, channels.data())),
                           "HcommChannelCreate");
            } else {
                for (uint32_t q = 0U; q < qpsPerPeer; ++q) {
                    const bool useMeshForQp = hybridClosMesh && ((q & 1U) != 0U);
                    for (uint32_t ps = 0U; ps < numPeers; ++ps) {
                        const uint32_t chIdx = q * numPeers + ps;
                        const uint32_t p = peerRanks[ps];
                        auto& ep = endpoints[useMeshForQp ? peerMeshEndpointIdx[p] : peerEndpointIdx[p]];
                        CheckHcomm(static_cast<int>(HcommChannelCreate(ep.handle, COMM_ENGINE_AIV, &descs[chIdx], 1U,
                                                                       &channels[chIdx])),
                                   "HcommChannelCreate");
                    }
                }
            }

            constexpr uint32_t kMaxReadyPolls = 60000U;
            std::vector<int32_t> statuses(totalChannels, HCOMM_CHANNEL_STATUS_CONNECTING);
            bool allChannelsReady = false;
            for (uint32_t poll = 0U; poll < kMaxReadyPolls; ++poll) {
                bool ready = true;
                if (endpoints.size() == 1U) {
                    const auto rc = HcommChannelGetStatus(channels.data(), totalChannels, statuses.data());
                    if (rc == 0) {
                        for (int32_t s : statuses) {
                            if (s >= HCOMM_CHANNEL_STATUS_FAILED_INTERNAL) {
                                throw std::runtime_error("DirectUrma HcommChannelGetStatus failed: status=" +
                                                         std::to_string(s));
                            }
                            ready &= (s == HCOMM_CHANNEL_STATUS_READY);
                        }
                    } else if (rc == HCCL_E_AGAIN) {
                        ready = false;
                    } else {
                        CheckHcomm(static_cast<int>(rc), "HcommChannelGetStatus");
                    }
                } else {
                    for (uint32_t chIdx = 0U; chIdx < totalChannels; ++chIdx) {
                        if (statuses[chIdx] == HCOMM_CHANNEL_STATUS_READY) continue;
                        const auto rc = HcommChannelGetStatus(&channels[chIdx], 1U, &statuses[chIdx]);
                        if (rc == 0) {
                            if (statuses[chIdx] >= HCOMM_CHANNEL_STATUS_FAILED_INTERNAL) {
                                throw std::runtime_error("DirectUrma HcommChannelGetStatus failed: status=" +
                                                         std::to_string(statuses[chIdx]));
                            }
                            ready &= (statuses[chIdx] == HCOMM_CHANNEL_STATUS_READY);
                        } else if (rc == HCCL_E_AGAIN) {
                            ready = false;
                        } else {
                            CheckHcomm(static_cast<int>(rc), "HcommChannelGetStatus");
                        }
                    }
                }
                if (ready) {
                    allChannelsReady = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (!allChannelsReady) {
                throw std::runtime_error("DirectUrma HcommChannelGetStatus timed out");
            }

            std::vector<ChannelHandle> table(static_cast<size_t>(qpsPerPeer) * world, 0);
            for (uint32_t q = 0U; q < qpsPerPeer; ++q) {
                for (uint32_t ps = 0U; ps < numPeers; ++ps) {
                    table[static_cast<size_t>(q) * world + peerRanks[ps]] = channels[q * numPeers + ps];
                }
            }
            // Encode active QPs per peer (1, 2, or 4) in the otherwise-unused self-rank entry table[rank].
            table[rank] = static_cast<uint64_t>(qpsPerPeer);
            const size_t tableBytes = table.size() * sizeof(ChannelHandle);
            CheckAcl(aclrtMalloc(&dev_table, tableBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(dev_table)");
            CheckAcl(aclrtMemcpy(dev_table, tableBytes, table.data(), tableBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                     "copy_dev_table");
        } catch (...) {
            if (stream != nullptr) {
                aclrtDestroyStream(stream);
            }
            Destroy();
            throw;
        }
    }
};

struct DirectUrmaCache {
    std::mutex* mu = new std::mutex();
    std::unordered_map<uint64_t, DirectUrmaContext*>* cache = new std::unordered_map<uint64_t, DirectUrmaContext*>();
};

inline DirectUrmaCache& GetDirectUrmaCache()
{
    static DirectUrmaCache instance;
    return instance;
}

inline bool UseClosDirectUrma()
{
    const char* raw = std::getenv("DEEPEP_MEGAMOE_URMA_CLOS");
    if (raw == nullptr) return false;
    const char* begin = raw;
    while (*begin == ' ' || *begin == '\t' || *begin == '\r' || *begin == '\n') ++begin;
    const char* end = begin + std::strlen(begin);
    while (end > begin && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - begin);
    if (len == 0U || (len == 1U && begin[0] == '0')) {
        return false;
    }
    if (len == 1U && begin[0] == '1') {
        return true;
    }
    throw std::invalid_argument("DEEPEP_MEGAMOE_URMA_CLOS must be 0 or 1");
}

inline uint64_t GetOrCreateDirectUrmaChannels(uint32_t rank, uint32_t world, uint64_t symmetric_address,
                                              uint64_t symmetric_bytes)
{
    // Default (DEEPEP_MEGAMOE_URMA_CLOS=0/unset): build POD HCOMM channels over intra-node FullMesh
    // (1DMESH P2P ports) so cross-node CLOS ports remain untouched while preserving Direct-WQE +
    // batched doorbell + 16-CV gmm2Output ring reuse.
    // Set DEEPEP_MEGAMOE_URMA_CLOS=1 to build POD HCOMM channels over the 6-port CLOS plane.
    const bool useClos = UseClosDirectUrma();
    auto& state = GetDirectUrmaCache();
    std::lock_guard<std::mutex> lock(*state.mu);
    const uint64_t key = symmetric_address ^ (static_cast<uint64_t>(world) << 56);
    auto it = state.cache->find(key);
    if (it != state.cache->end()) {
        if (it->second->use_clos != useClos) {
            throw std::invalid_argument("DEEPEP_MEGAMOE_URMA_CLOS changed on active symmetric buffer");
        }
        ++it->second->refs;
        return reinterpret_cast<uint64_t>(it->second->dev_table);
    }
    auto* ctx = new DirectUrmaContext();
    try {
        ctx->Init(rank, world, symmetric_address, symmetric_bytes, useClos);
    } catch (...) {
        delete ctx;
        throw;
    }
    ctx->refs = 1U;
    (*state.cache)[key] = ctx;
    return reinterpret_cast<uint64_t>(ctx->dev_table);
}

inline void ReleaseDirectUrmaChannels(uint32_t world, uint64_t symmetric_address) noexcept
{
    auto& state = GetDirectUrmaCache();
    std::lock_guard<std::mutex> lock(*state.mu);
    const uint64_t key = symmetric_address ^ (static_cast<uint64_t>(world) << 56);
    auto it = state.cache->find(key);
    if (it == state.cache->end()) return;
    auto* ctx = it->second;
    if (ctx->refs > 0U) --ctx->refs;
    if (ctx->refs == 0U && aclshmemx_init_status() == ACLSHMEM_STATUS_IS_INITIALIZED) {
        aclrtSynchronizeDevice();
        aclshmem_barrier_all();
        ctx->Destroy();
        state.cache->erase(it);
        delete ctx;
    }
}

}  // namespace deepep::megamoe
