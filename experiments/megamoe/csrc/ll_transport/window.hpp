// Adapted from DeepGEMM-Ascend-public 2b14c07, csrc/backends/hccl.hpp.
// Copyright (c) 2026 DeepSeek. MIT license, see LICENSE.
#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <c10/util/Exception.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

namespace deepep::megamoe::ll {

inline constexpr uint32_t kRanks = 64;
inline constexpr uint32_t kLocalRanks = 8;
inline constexpr uint32_t kRemoteRanks = kRanks - kLocalRanks;
inline constexpr uint32_t kOwners = 32;
inline constexpr uint32_t kPlanes = 2;

#define DEEPEP_LL_CHECK(call)                                               \
    do {                                                                    \
        const int ll_result = static_cast<int>(call);                       \
        TORCH_CHECK(ll_result == 0, #call, " failed with code ", ll_result); \
    } while (false)

using DeviceAllocation = std::unique_ptr<void, decltype(&aclrtFree)>;

// Keep a small collective scratch allocation through setup, including a
// failed large allocation. No agreement or extra traffic on the forward path.
template <typename T>
class HostExchange {
    static constexpr size_t kRecvBytes = kRanks * sizeof(T);
    HcclComm comm_;
    DeviceAllocation storage_{nullptr, &aclrtFree};

public:
    explicit HostExchange(HcclComm comm) : comm_(comm)
    {
        void* ptr = nullptr;
        DEEPEP_LL_CHECK(aclrtMalloc(&ptr, kRecvBytes + sizeof(T), ACL_MEM_MALLOC_NORMAL_ONLY));
        storage_.reset(ptr);
    }

    std::vector<T> gather(const T& local) const
    {
        std::vector<T> remote(kRanks);
        auto* send = static_cast<uint8_t*>(storage_.get()) + kRecvBytes;
        DEEPEP_LL_CHECK(aclrtMemcpy(send, sizeof(T), &local, sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE));
        auto stream = c10_npu::getCurrentNPUStream().stream();
        DEEPEP_LL_CHECK(HcclAllGather(send, storage_.get(), sizeof(T), HCCL_DATA_TYPE_UINT8, comm_, stream));
        DEEPEP_LL_CHECK(aclrtSynchronizeStream(stream));
        DEEPEP_LL_CHECK(aclrtMemcpy(remote.data(), kRecvBytes, storage_.get(), kRecvBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        return remote;
    }
};

// HCCL 9.2 has no unregister operation for HcclCommMemReg. Keep the registered
// allocation and UBMEM mappings for process lifetime. Only the CTP resources
// are acquired and destroyed on every lease. All ranks acquire in group order.
struct Window {
    std::string group;
    HcclComm comm;
    int32_t device;
    uint32_t rank;
    uint64_t bytes;
    uint64_t slot;
    std::string tag;
    void* base = nullptr;
    HcclMemHandle registration = nullptr;
    std::array<int64_t, kRanks> offsets{};
    bool leased = false;

    Window(const std::string& group, HcclComm comm, int32_t device, uint32_t rank, uint64_t bytes, uint64_t index,
           DeviceAllocation allocation)
        : group(group), comm(comm), device(device), rank(rank), bytes(bytes), slot(index),
          tag("deepep_ll_" + std::to_string(index)), base(allocation.get())
    {
        CommMem region{};
        region.type = COMM_MEM_TYPE_DEVICE;
        region.addr = base;
        region.size = bytes;
        DEEPEP_LL_CHECK(HcclCommMemReg(comm, tag.c_str(), &region, &registration));
        allocation.release();
        // After registration, even a failed peer exchange cannot free the VA.
        uint32_t* layers = nullptr;
        uint32_t count = 0;
        DEEPEP_LL_CHECK(HcclRankGraphGetLayers(comm, &layers, &count));
        TORCH_CHECK(count > 1 && layers, "EP64 LL requires UBMEM layer 1");
        std::array<HcclChannelDesc, kRanks - 1> desc{};
        DEEPEP_LL_CHECK(HcclChannelDescInit(desc.data(), desc.size()));
        for (uint32_t i = 0; i < desc.size(); ++i) {
            const uint32_t peer = i < rank ? i : i + 1;
            auto& d = desc[i];
            CommLink* links = nullptr;
            uint32_t n = 0;
            DEEPEP_LL_CHECK(HcclRankGraphGetLinks(comm, layers[1], rank, peer, &links, &n));
            uint32_t j = 0;
            while (j < n && links[j].linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) ++j;
            TORCH_CHECK(j < n, "Missing UBMEM link from rank ", rank, " to ", peer);
            const auto& link = links[j];
            d.remoteRank = peer;
            d.channelProtocol = link.linkAttr.linkProtocol;
            d.localEndpoint.protocol = link.srcEndpointDesc.protocol;
            d.localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
            d.localEndpoint.loc = link.srcEndpointDesc.loc;
            d.remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
            d.remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
            d.remoteEndpoint.loc = link.dstEndpointDesc.loc;
            d.notifyNum = 3;
            d.memHandles = &registration;
            d.memHandleNum = 1;
        }

        std::array<ChannelHandle, kRanks - 1> handles{};
        DEEPEP_LL_CHECK(HcclChannelAcquire(comm, COMM_ENGINE_AIV, desc.data(), desc.size(), handles.data()));
        for (uint32_t i = 0; i < handles.size(); ++i) {
            uint32_t n = 0;
            CommMem* memories = nullptr;
            char** tags = nullptr;
            DEEPEP_LL_CHECK(HcclChannelGetRemoteMems(comm, handles[i], &n, &memories, &tags));
            const auto peer = desc[i].remoteRank;
            TORCH_CHECK(memories && tags, "Missing UBMEM table for peer ", peer);
            uint32_t j = 0;
            while (j < n && (!tags[j] || tag != tags[j])) ++j;
            TORCH_CHECK(j < n && memories[j].addr && memories[j].size == bytes,
                        "Missing or mismatched EP64 LL registration ", tag, " for peer ", peer);
            offsets[peer] = reinterpret_cast<int64_t>(memories[j].addr) - reinterpret_cast<int64_t>(base);
        }
    }

    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    static std::shared_ptr<Window> acquire(const std::string& group, uint32_t rank, uint64_t bytes)
    {
        TORCH_CHECK(!group.empty() && rank < kRanks && bytes > 0 && bytes <= INT64_MAX, "Invalid EP64 LL window");
        HcclComm comm = nullptr;
        DEEPEP_LL_CHECK(HcclCommGetHandleWithName(group.c_str(), &comm));
        TORCH_CHECK(comm, "No HCCL communicator for ", group);
        uint32_t size = 0, actual_rank = 0;
        DEEPEP_LL_CHECK(HcclGetRankSize(comm, &size));
        DEEPEP_LL_CHECK(HcclGetRankId(comm, &actual_rank));
        TORCH_CHECK(size == kRanks && rank == actual_rank, "EP64 LL group size or group rank mismatch");
        int32_t device = -1;
        DEEPEP_LL_CHECK(aclrtGetDevice(&device));

        struct Pool {
            std::mutex mutex;
            std::vector<std::unique_ptr<Window>> windows;
            std::map<HcclComm, uint64_t> next;
        };
        static auto* pool = new Pool;
        Window* window = nullptr;
        {
            std::lock_guard<std::mutex> lock(pool->mutex);
            // A saved Tensor view may keep a previous lease live on only
            // some ranks. Select a common slot before anyone clears a window
            // or enters HcclChannelAcquire. Check in pages, without a slot cap.
            struct Proposal {
                uint64_t bytes, next, free_mask;
                int64_t status;
            };
            HostExchange<Proposal> exchange(comm);
            auto& next = pool->next[comm];
            for (uint64_t first = 0;; first += 64) {
                std::array<Window*, 64> candidates{};
                uint64_t mask = 0;
                for (const auto& w : pool->windows) {
                    if (!w->leased && w->comm == comm && w->group == group && w->device == device &&
                        w->rank == rank && w->bytes == bytes && w->slot >= first && w->slot - first < 64) {
                        candidates[w->slot - first] = w.get();
                        mask |= uint64_t{1} << (w->slot - first);
                    }
                }
                for (const auto& peer : exchange.gather({bytes, next, mask, 0})) {
                    TORCH_CHECK(peer.bytes == bytes, "EP64 LL window capacities differ across ranks");
                    next = std::max(next, peer.next);
                    mask &= peer.free_mask;
                }
                if (mask) window = candidates[__builtin_ctzll(mask)];
                if (window || first + 64 >= next) break;
            }

            void* ptr = window ? window->base : nullptr;
            int status = window ? ACL_SUCCESS : aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
            DeviceAllocation fresh(window ? nullptr : ptr, &aclrtFree);
            // This also invalidates stale jetty cache entries on slot reuse.
            if (status == ACL_SUCCESS) status = aclrtMemset(ptr, bytes, 0, bytes);
            const auto states = exchange.gather({bytes, next, 0, status});
            for (uint32_t i = 0; i < kRanks; ++i) {
                TORCH_CHECK(states[i].status == ACL_SUCCESS, "EP64 LL window setup failed on rank ", i,
                            " with code ", states[i].status);
            }
            if (!window) {
                pool->windows.push_back(std::make_unique<Window>(group, comm, device, rank, bytes, next++,
                                                                  std::move(fresh)));
                window = pool->windows.back().get();
            }
            window->leased = true;
        }
        return std::shared_ptr<Window>(window, [](Window* w) {
            std::lock_guard<std::mutex> lock(pool->mutex);
            w->leased = false;
        });
    }
};

#undef DEEPEP_LL_CHECK

}  // namespace deepep::megamoe::ll
