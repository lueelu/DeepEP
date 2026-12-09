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
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace deepep::megamoe {

struct DirectUrmaContext {
    uint32_t rank = 0;
    uint32_t world = 0;
    EndpointHandle endpoint = nullptr;
    HcommMemHandle memory = nullptr;
    std::vector<ChannelHandle> channels;
    std::vector<std::string> names;
    void* dev_table = nullptr;
    uint32_t refs = 0;

    ~DirectUrmaContext() = default;

    void Destroy() noexcept
    {
        if (!channels.empty()) {
            HcommChannelDestroy(channels.data(), static_cast<uint32_t>(channels.size()));
            channels.clear();
        }
        if (memory != nullptr && endpoint != nullptr) {
            HcommMemUnreg(endpoint, memory);
            memory = nullptr;
        }
        if (endpoint != nullptr) {
            HcommEndpointDestroy(endpoint);
            endpoint = nullptr;
        }
        if (dev_table != nullptr) {
            aclrtFree(dev_table);
            dev_table = nullptr;
        }
    }

    // Restrict Direct-WQE HcommChannel link building strictly to POD (mesh_clos + board 3/7),
    // and directly resolve the widest CLOS UBC_CTP EndpointDesc via HcommEndpointGetDescs
    // without creating any HcclComm (avoiding HCCL socket / netType incompatibilities).
    // UBX (board 0x44 / global_clos) and other products keep standard aclshmem transport.
    static bool FindLocalPodWidestEndpoint(EndpointDesc& outDesc)
    {
        if (!Py_IsInitialized()) return false;
        uint8_t targetEid[COMM_ADDR_EID_LEN]{};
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
            std::string bestHex;
            size_t bestPorts = 0;
            const std::string physStr = std::to_string(phys);
            for (auto r : root["rank_list"]) {
                if (pybind11::str(r["device_id"]).cast<std::string>() != physStr) continue;
                for (auto level : r["level_list"]) {
                    if (pybind11::str(level["net_type"]).cast<std::string>() != "CLOS") continue;
                    for (auto ep : level["rank_addr_list"]) {
                        if (pybind11::str(ep["addr_type"]).cast<std::string>() != "EID") continue;
                        const size_t nPorts = pybind11::len(ep["ports"]);
                        if (nPorts > bestPorts) {
                            bestPorts = nPorts;
                            bestHex = pybind11::str(ep["addr"]).cast<std::string>();
                        }
                    }
                }
            }
            if (bestHex.size() != COMM_ADDR_EID_LEN * 2U || bestPorts == 0U) return false;
            auto hexVal = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            for (size_t i = 0; i < COMM_ADDR_EID_LEN; ++i) {
                const int hi = hexVal(bestHex[2U * i]);
                const int lo = hexVal(bestHex[2U * i + 1U]);
                if (hi < 0 || lo < 0) return false;
                targetEid[i] = static_cast<uint8_t>((hi << 4) | lo);
            }
        } catch (...) {
            return false;
        }

        int32_t devId = 0;
        if (aclrtGetDevice(&devId) != ACL_SUCCESS) return false;
        uint32_t descNum = 0;
        if (HcommEndpointGetDescNum(devId, &descNum) != 0 || descNum == 0U) return false;
        std::vector<EndpointDesc> descs(descNum);
        EndpointDescInit(descs.data(), descNum);
        if (HcommEndpointGetDescs(devId, &descNum, descs.data()) != 0) return false;
        for (uint32_t i = 0U; i < descNum; ++i) {
            if (descs[i].protocol == COMM_PROTOCOL_UBC_CTP &&
                descs[i].commAddr.type == COMM_ADDR_TYPE_EID &&
                std::memcmp(descs[i].commAddr.eid, targetEid, COMM_ADDR_EID_LEN) == 0) {
                outDesc = descs[i];
                return true;
            }
        }
        return false;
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

    void Init(uint32_t r, uint32_t w, uint64_t symmetric_address, uint64_t symmetric_bytes)
    {
        rank = r;
        world = w;
        if (world <= 1U) return;

        EndpointDesc localDesc{};
        EndpointDescInit(&localDesc, 1U);
        const uint64_t localIsPod = FindLocalPodWidestEndpoint(localDesc) ? 1ULL : 0ULL;

        aclrtStream stream = nullptr;
        CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

        constexpr size_t kFlagBytes = sizeof(uint64_t);
        uint64_t savedFlag = 0;
        aclshmemx_barrier_all_on_stream(stream);
        CheckAcl(aclrtSynchronizeStream(stream), "barrier0");

        CheckAcl(aclrtMemcpy(&savedFlag, kFlagBytes, reinterpret_cast<void*>(symmetric_address), kFlagBytes,
                             ACL_MEMCPY_DEVICE_TO_HOST),
                 "save_flag");
        CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kFlagBytes, &localIsPod, kFlagBytes,
                             ACL_MEMCPY_HOST_TO_DEVICE),
                 "put_flag");
        aclshmemx_barrier_all_on_stream(stream);
        CheckAcl(aclrtSynchronizeStream(stream), "barrier1");

        bool allPod = true;
        for (uint32_t p = 0U; p < world; ++p) {
            void* peer_sym = aclshmem_ptr(reinterpret_cast<void*>(symmetric_address), static_cast<int32_t>(p));
            if (peer_sym == nullptr) {
                allPod = false;
                break;
            }
            uint64_t peerPod = 0;
            CheckAcl(aclrtMemcpy(&peerPod, kFlagBytes, peer_sym, kFlagBytes, ACL_MEMCPY_DEVICE_TO_HOST), "get_is_pod");
            if (peerPod == 0ULL) {
                allPod = false;
            }
        }
        aclshmemx_barrier_all_on_stream(stream);
        CheckAcl(aclrtSynchronizeStream(stream), "barrier2");

        CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kFlagBytes, &savedFlag, kFlagBytes,
                             ACL_MEMCPY_HOST_TO_DEVICE),
                 "restore_flag");
        aclshmemx_barrier_all_on_stream(stream);
        CheckAcl(aclrtSynchronizeStream(stream), "barrier3");

        if (!allPod) {
            aclrtDestroyStream(stream);
            return;
        }

        struct Bootstrap {
            EndpointDesc descriptor{};
            uint32_t port = 0;
        };
        Bootstrap local{};
        local.descriptor = localDesc;
        CheckHcomm(static_cast<int>(HcommEndpointCreate(&local.descriptor, &endpoint)), "HcommEndpointCreate");
        CommMem region{};
        region.type = COMM_MEM_TYPE_DEVICE;
        region.addr = reinterpret_cast<void*>(symmetric_address);
        region.size = symmetric_bytes;
        CheckHcomm(static_cast<int>(HcommMemReg(endpoint, "mm_du_w0", &region, &memory)), "HcommMemReg");
        CheckHcomm(static_cast<int>(HcommEndpointGetListenPort(endpoint, &local.port)), "HcommEndpointGetListenPort");

        std::vector<Bootstrap> remote(world);
        constexpr size_t kBootBytes = sizeof(Bootstrap);
        std::vector<uint8_t> savedBoot(kBootBytes, 0);
        aclshmemx_barrier_all_on_stream(stream);
        CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier0");
        CheckAcl(aclrtMemcpy(savedBoot.data(), kBootBytes, reinterpret_cast<void*>(symmetric_address), kBootBytes,
                             ACL_MEMCPY_DEVICE_TO_HOST),
                 "save_boot_sym");
        CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kBootBytes, &local, kBootBytes,
                             ACL_MEMCPY_HOST_TO_DEVICE),
                 "put_boot_sym");
        aclshmemx_barrier_all_on_stream(stream);
        CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier1");
        for (uint32_t p = 0U; p < world; ++p) {
            void* peer_sym = aclshmem_ptr(reinterpret_cast<void*>(symmetric_address), static_cast<int32_t>(p));
            if (peer_sym == nullptr) {
                aclrtDestroyStream(stream);
                throw std::runtime_error("DirectUrma: aclshmem_ptr(peer) returned null");
            }
            CheckAcl(aclrtMemcpy(&remote[p], kBootBytes, peer_sym, kBootBytes, ACL_MEMCPY_DEVICE_TO_HOST),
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

        std::vector<uint32_t> peerRanks;
        peerRanks.reserve(world - 1U);
        for (uint32_t p = 0U; p < world; ++p) {
            if (p != rank) peerRanks.push_back(p);
        }
        const uint32_t numPeers = static_cast<uint32_t>(peerRanks.size());
        channels.resize(numPeers);
        names.resize(numPeers);
        std::vector<HcommChannelDesc> descs(numPeers);
        CheckHcomm(static_cast<int>(HcommChannelDescInit(descs.data(), numPeers)), "HcommChannelDescInit");
        for (uint32_t ps = 0U; ps < numPeers; ++ps) {
            const uint32_t p = peerRanks[ps];
            names[ps] = "mm_du/" + std::to_string(std::min(rank, p)) + "-" + std::to_string(std::max(rank, p));
            auto& d = descs[ps];
            d.remoteEndpoint = remote[p].descriptor;
            d.notifyNum = 3;
            d.memHandles = &memory;
            d.memHandleNum = 1;
            d.role = rank < p ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
            d.port = rank < p ? local.port : remote[p].port;
            d.channelName = names[ps].c_str();
        }
        CheckHcomm(static_cast<int>(HcommChannelCreate(endpoint, COMM_ENGINE_AIV, descs.data(), numPeers,
                                                       channels.data())),
                   "HcommChannelCreate");

        std::vector<int32_t> statuses(numPeers, 1);
        while (true) {
            const auto rc = HcommChannelGetStatus(channels.data(), numPeers, statuses.data());
            if (rc == 0) {
                bool ready = true;
                for (int32_t s : statuses) ready &= (s == 0);
                if (ready) break;
            } else if (rc != HCCL_E_AGAIN) {
                CheckHcomm(static_cast<int>(rc), "HcommChannelGetStatus");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }

        std::vector<ChannelHandle> table(world, 0);
        for (uint32_t ps = 0U; ps < numPeers; ++ps) {
            table[peerRanks[ps]] = channels[ps];
        }
        const size_t tableBytes = table.size() * sizeof(ChannelHandle);
        CheckAcl(aclrtMalloc(&dev_table, tableBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(dev_table)");
        CheckAcl(aclrtMemcpy(dev_table, tableBytes, table.data(), tableBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                 "copy_dev_table");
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

inline uint64_t GetOrCreateDirectUrmaChannels(uint32_t rank, uint32_t world, uint64_t symmetric_address,
                                              uint64_t symmetric_bytes)
{
    auto& state = GetDirectUrmaCache();
    std::lock_guard<std::mutex> lock(*state.mu);
    const uint64_t key = symmetric_address ^ (static_cast<uint64_t>(world) << 56);
    auto it = state.cache->find(key);
    if (it != state.cache->end()) {
        ++it->second->refs;
        return reinterpret_cast<uint64_t>(it->second->dev_table);
    }
    auto* ctx = new DirectUrmaContext();
    ctx->Init(rank, world, symmetric_address, symmetric_bytes);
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
