/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef DEEPEP_EP_GMM_FUSED_SHMEM_GROUP_HPP
#define DEEPEP_EP_GMM_FUSED_SHMEM_GROUP_HPP

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace deepep::ep_gmm_fused {

struct ShmemGroupConfig {
    int32_t device;
    uint32_t rank;
    uint32_t worldSize;
    uint32_t ranksPerNode;  // Consecutive rank-group size; independent of host placement.
    uint32_t lanes;
    uint64_t heapBytes;
    uint64_t fftsAddress;
};

class ShmemGroup {
public:
    static ShmemGroup& Instance();
    static uint32_t MaxWorldSize();
    void Initialize(int32_t device, int64_t rank, int64_t worldSize, int64_t lanes, int64_t heapBytes,
                    const std::string& endpoint, const std::vector<int64_t>& uid, int64_t groupSize);
    void Destroy(int32_t device);

    // Operators hold this lock across config access, cleanup registration, and enqueue.
    std::unique_lock<std::mutex> Lock();
    const ShmemGroupConfig& GetConfig(int32_t device) const;
    void MarkFailed();

    // Register once per operator before its first collective allocation. All ranks
    // register in the same order. Each callback drains its work and frees its allocations.
    void RegisterCleanup(void (*cleanup)());

private:
    ShmemGroup() = default;

    std::mutex mutex_;
    ShmemGroupConfig config_{};
    std::vector<void (*)()> cleanups_;
    bool initialized_{false};
    bool poisoned_{false};
};

}  // namespace deepep::ep_gmm_fused

#endif
