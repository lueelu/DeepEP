#pragma once

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include <torch/custom_class.h>
#include "runtime/udma_qp_reservation.h"
#include "runtime/notify_host_wait.h"

std::vector<int64_t> GetShmemUniqueId();
std::tuple<int64_t, std::vector<int64_t>> GetShmemBootstrap(const std::string& key);

class ShmemInstance : public torch::jit::CustomClassHolder {
public:
    ShmemInstance(int64_t rank, int64_t world_size, std::string ip_port);
    ShmemInstance(int64_t rank, int64_t world_size, std::string ip_port, int64_t data_op_engine_type,
                  bool use_1g_huge_pages = false, std::vector<int64_t> unique_id = {}, std::string bootstrap_key = {},
                  bool shared_jetty = false, bool token_schedule = false, int64_t udma_dispatch_peer_order = 0,
                  int64_t udma_combine_peer_order = 0, int64_t udma_ranks_per_group = 0,
                  int64_t udma_peers_per_group_per_worker = 0, int64_t udma_workers_per_peer = 1,
                  int64_t udma_qps_per_worker = 1, bool auto_resources = false, std::string auto_qp_plans = {},
                  bool combine_notify = false, bool fused_layout_notify = false, int64_t shmem_init_timeout_secs = 600);

    ~ShmemInstance();

    ShmemInstance(const ShmemInstance&) = delete;
    ShmemInstance& operator=(const ShmemInstance&) = delete;

    void Init();
    void Init(int64_t local_mem_size);
    void Init(int64_t local_mem_size, int64_t workspace_size);
    void Barrier();
    void WaitHandle(aclrtStream stream) const;
    void Synchronize(aclrtStream stream) const;
    void Destroy();
    // BufferRuntime has already synchronized before freeing its allocations.
    // Unlike the destructor, propagate cleanup errors to the caller.
    void DestroyAfterBarrier();
    void AbortLocal();
    bool LocalAbortStarted() const
    {
        return local_abort_started_;
    }
    std::shared_ptr<ascend_deepep::runtime::NotifyHostWait> HostWaitControl() const
    {
        return notify_host_wait_;
    }
    // Serialized fresh dispatches may publish counts before Notify finishes.
    void* PrepareNotifyHostCounts(std::size_t count);
    std::vector<int32_t> WaitNotifyHostCounts(std::size_t count, int64_t* total_observed_ns = nullptr);
    uint64_t NpuTimeoutCycles() const
    {
        return npu_timeout_cycles_;
    }
    std::vector<int64_t> ConfigureTuning(int64_t dispatch_order, int64_t combine_order, int64_t group_peers,
                                         int64_t workers, int64_t qps);

    // Launch-local values; resolving this object never mutates the resource owner.
    struct LaunchPlan {
        uint32_t order, group, peers, workers, qps, visit;
        int64_t self_copy;
        uint32_t weight_mode;
    };
    LaunchPlan ResolveLaunch(const std::vector<int64_t>& values, bool combine, int64_t peers, int64_t visit,
                             int64_t cores) const;

    uint32_t InstanceId() const
    {
        return instance_id_;
    }
    uint64_t FftsAddr() const;
    bool Initialized() const;
    bool IsAvailable() const;
    int64_t Rank() const;
    int64_t WorldSize() const;
    void* WorkspacePtr() const;
    bool Use1gHugePages() const;
    bool CombineNotify() const
    {
        return combine_notify_;
    }
    bool FusedLayoutNotify() const
    {
        return fused_layout_notify_;
    }
    bool SharedJetty() const
    {
        return shared_jetty_;
    }
    bool TokenSchedule() const
    {
        return token_schedule_;
    }
    uint32_t DevicePeerOrder() const
    {
        return qp_reservation_.DeviceOrder();
    }
    uint32_t DispatchPeerOrder() const
    {
        return dispatch_peer_order_;
    }
    uint32_t CombinePeerOrder() const
    {
        return combine_peer_order_;
    }
    uint32_t RanksPerGroup() const
    {
        return ranks_per_group_;
    }
    uint32_t WorkersPerPeer() const
    {
        return workers_per_peer_;
    }
    uint32_t QpsPerWorker() const
    {
        return qps_per_worker_;
    }
    uint32_t PeersPerGroupPerWorker() const
    {
        return peers_per_group_per_worker_;
    }

private:
    const bool combine_notify_ = false;
    const bool fused_layout_notify_ = false;
    const uint32_t shmem_init_timeout_secs_;
    uint64_t npu_timeout_cycles_ = 0;
    uint32_t shmem_sync_timeout_us_ = 0;
    uint32_t notify_host_timeout_seconds_ = 0;

    std::vector<uint64_t> PeerQpMasks() const;
    void InitRuntime();
    aclrtContext device_context_ = nullptr;
    void AllocateHugePageWorkspace();
    void ReleaseHugePageWorkspace();
    void ReleaseNotifyHostCounts();
    bool local_abort_started_ = false;
    bool sdk_released_ = false;
    void DestroyImpl(bool synchronize);
    void DestroyNoThrow() noexcept;

    uint32_t instance_id_ = 0;
    int rank_;
    int world_size_;
    uint64_t local_mem_size_;
    uint64_t workspace_size_;
    uint64_t workspace_allocation_size_;
    std::string ip_port_;
    std::vector<int64_t> unique_id_;
    std::string bootstrap_key_;
    int64_t data_op_engine_type_;
    bool use_1g_huge_pages_;
    bool shared_jetty_;
    bool tuning_session_ = false;
    bool auto_resources_ = false;
    std::string qp_plan_spec_;
    ascend_deepep::udma::QpReservation qp_reservation_;
    bool token_schedule_;
    uint32_t dispatch_peer_order_ = 0;
    uint32_t combine_peer_order_ = 0;
    uint32_t ranks_per_group_ = 0;
    uint32_t peers_per_group_per_worker_ = 0;
    uint32_t workers_per_peer_ = 1;
    uint32_t qps_per_worker_ = 1;
    bool initialized_;
    bool acquired_global_runtime_;
    bool workspace_source_mapped_;

    aclrtDrvMemHandle workspace_handle_;
    void* workspace_source_ptr_;
    void* workspace_ptr_;

    uint64_t ffts_addr_;
    void* notify_host_counts_ = nullptr;
    void* notify_device_counts_ = nullptr;
    std::size_t notify_count_capacity_ = 0;
    bool notify_host_unavailable_ = false;
    bool notify_host_pending_ = false;
    const std::shared_ptr<ascend_deepep::runtime::NotifyHostWait> notify_host_wait_ =
        std::make_shared<ascend_deepep::runtime::NotifyHostWait>();
};
