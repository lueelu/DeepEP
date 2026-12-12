/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "runtime/buffer_runtime.h"
#include "runtime/instances.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include <acl/acl.h>

#include "common/check.h"
#include "common/dispatch_output.h"
#include "common/platform.h"
#include "ops/launcher.h"
#include "ops/unpermute.h"
#include "ops/combine.h"
#include "ops/dispatch.h"
#include "ops/permute.h"
#include "shmem.h"
#include "tiling/platform/platform_ascendc.h"

extern "C" uint64_t direct_multi_instance_abi_5();

namespace ascend_deepep::runtime {
namespace {

// Address translation alone is insufficient: SHMEM reserves peer VA slots
// even for unreachable peers. Query the actual imported allocation range.
inline std::string MteMappingError(void* address, std::size_t bytes)
{
    if (address == nullptr || bytes == 0) {
        return "missing symmetric address or size";
    }
    void* base = nullptr;
    std::size_t size = 0;
    const auto status = aclrtMemGetAddressRange(address, &base, &size);
    if (status != ACL_SUCCESS) {
        return "aclrtMemGetAddressRange failed: " + std::to_string(status);
    }
    const auto begin = reinterpret_cast<uintptr_t>(base);
    const auto pointer = reinterpret_cast<uintptr_t>(address);
    if (base == nullptr || pointer < begin || pointer - begin > size || bytes > size - (pointer - begin)) {
        return "imported allocation does not cover the symmetric region";
    }
    return {};
}

constexpr int64_t kMinimumEpWorldSize = 2;
constexpr int64_t kDeviceLargePageBytes = 2LL * 1024LL * 1024LL;
constexpr int64_t kCommMetaBytes = 2LL * 1024LL * 1024LL;

int64_t ResolveDataOpEngineType(const std::string& transport)
{
    if (transport == "auto" || transport == "mte") {
        return ACLSHMEM_DATA_OP_MTE;
    }
    if (transport == "roce") {
        return ACLSHMEM_DATA_OP_ROCE;
    }
    if (transport == "sdma") {
        return ACLSHMEM_DATA_OP_SDMA;
    }
    if (transport == "udma") {
        // URMA dispatch/combine use UDMA for token payloads while compact
        // metadata and local copies continue to use the MTE path.
        return ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA;
    }
    throw std::invalid_argument("unsupported transport: " + transport);
}

void ValidateHugePageMode(bool use_1g_huge_pages, int64_t num_bytes, int64_t data_op_engine_type)
{
    if (!use_1g_huge_pages) {
        return;
    }
    if (num_bytes <= 0) {
        throw std::invalid_argument("use_1g_huge_pages requires a non-empty communication workspace");
    }
    constexpr int64_t kSupportedEngines = ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA;
    if ((data_op_engine_type & ~kSupportedEngines) != 0) {
        throw std::invalid_argument("use_1g_huge_pages currently supports only MTE and UDMA transports");
    }
}

int64_t ValidateAndGetLocalMemSize(int64_t rank, int64_t num_ranks, int64_t num_bytes, const std::string& transport)
{
    if (rank < 0 || num_ranks < kMinimumEpWorldSize || rank >= num_ranks) {
        throw std::invalid_argument("Buffer requires 0 <= rank < num_ranks and num_ranks >= 2");
    }
    if (num_bytes < 0) {
        throw std::invalid_argument("num_bytes must be greater than or equal to zero");
    }
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    TORCH_CHECK(num_ranks <= std::numeric_limits<uint32_t>::max(), "num_ranks must fit uint32");
    const int64_t control_bytes =
        transport == "udma"
            ? static_cast<int64_t>(ascend_deepep::udma::OutputControlBytes(static_cast<uint32_t>(num_ranks)))
            : 0;
    if (num_bytes > kMax - kCommMetaBytes - control_bytes) {
        throw std::overflow_error("requested communication buffer size is too large");
    }
    const int64_t required = num_bytes + kCommMetaBytes + control_bytes;
    if (required > kMax - (kDeviceLargePageBytes - 1)) {
        throw std::overflow_error("aligned communication buffer size is too large");
    }
    return ((required + kDeviceLargePageBytes - 1) / kDeviceLargePageBytes) * kDeviceLargePageBytes;
}

int64_t GetDeviceNumAiv()
{
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "failed to get the AscendC platform manager");
    const int64_t num_aiv = static_cast<int64_t>(platform->GetCoreNumAiv());
    TORCH_CHECK(num_aiv > 0, "AscendC reported an invalid AIV core count: ", num_aiv);
    return num_aiv;
}

}  // namespace

BufferRuntime::BufferRuntime(int64_t rank, int64_t num_ranks, int64_t num_bytes, const std::string& transport,
                             bool low_latency_mode, const std::string& ip_port, bool use_1g_huge_pages,
                             const std::vector<int64_t>& unique_id, const std::string& bootstrap_key, bool shared_jetty,
                             bool token_schedule, int64_t udma_dispatch_peer_order, int64_t udma_combine_peer_order,
                             int64_t udma_ranks_per_group, int64_t udma_peers_per_group_per_worker,
                             int64_t udma_workers_per_peer, int64_t udma_qps_per_worker, bool auto_resources,
                             std::string auto_qp_plans, bool combine_notify, bool fused_layout_notify,
                             int64_t shmem_init_timeout_secs, bool compact_dispatch_workspace)
    : rank_(rank),
      num_ranks_(num_ranks),
      num_bytes_(num_bytes),
      local_mem_size_(ValidateAndGetLocalMemSize(rank, num_ranks, num_bytes, transport)),
      transport_(transport),
      data_op_engine_type_(ResolveDataOpEngineType(transport)),
      low_latency_mode_(low_latency_mode),
      use_1g_huge_pages_(use_1g_huge_pages),
      compact_dispatch_workspace_(compact_dispatch_workspace),
      shmem_(std::make_shared<ShmemInstance>(
          rank, num_ranks, ip_port, data_op_engine_type_, use_1g_huge_pages, unique_id, bootstrap_key, shared_jetty,
          token_schedule, udma_dispatch_peer_order, udma_combine_peer_order, udma_ranks_per_group,
          udma_peers_per_group_per_worker, udma_workers_per_peer, udma_qps_per_worker, auto_resources, auto_qp_plans,
          combine_notify, fused_layout_notify, shmem_init_timeout_secs)),
      notify_host_wait_(shmem_->HostWaitControl())
{
    TORCH_CHECK(!compact_dispatch_workspace_ || (data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA),
                "direct dispatch payload workspace requires UDMA");
    TORCH_CHECK(direct_multi_instance_abi_5() == ((uint64_t(sizeof(ascend_deepep::DispatchTilingData)) << 32) |
                                                  uint64_t(sizeof(ascend_deepep::CombineTilingData))),
                "Kernel/native tiling ABI mismatch; rebuild and install with scripts/build.sh");

    ValidateHugePageMode(use_1g_huge_pages_, num_bytes_, data_op_engine_type_);
    num_device_aiv_ = GetDeviceNumAiv();
    try {
        if (use_1g_huge_pages_) {
            // The fixed prefix owns the workspace; the tail owns comm metadata
            // and, for UDMA, the independently-lived output address mailbox.
            // The metadata heap retains SHMEM's 2 MiB alignment even when
            // the payload workspace is independently allocated with 1 GiB pages.
            const auto metadata_heap_bytes = ValidateAndGetLocalMemSize(rank_, num_ranks_, 0, transport_);
            shmem_->Init(metadata_heap_bytes, num_bytes_);
        } else {
            shmem_->Init(local_mem_size_);
        }
    } catch (const std::exception& error) {
        DestroyNoThrow();
        throw std::runtime_error("failed to initialize CANN SHMEM transport '" + transport_ + "': " + error.what());
    }
    initialized_ = true;
    try {
        AllocateCommMeta();
        AllocateWorkspace();
    } catch (...) {
        DestroyNoThrow();
        throw;
    }
}

BufferRuntime::~BufferRuntime() noexcept
{
    DestroyNoThrow();
}

bool BufferRuntime::IsInitialized() const
{
    return initialized_ && shmem_ != nullptr && shmem_->Initialized();
}

std::vector<int64_t> BufferRuntime::ConfigureTuning(int64_t dispatch_order, int64_t combine_order, int64_t group_peers,
                                                    int64_t workers, int64_t qps)
{
    TORCH_CHECK(IsInitialized(), "Buffer is not initialized");
    return shmem_->ConfigureTuning(dispatch_order, combine_order, group_peers, workers, qps);
}

void BufferRuntime::Barrier()
{
    if (!IsInitialized()) {
        throw std::runtime_error("Buffer runtime is not initialized");
    }
    shmem_->Barrier();
}

void BufferRuntime::Destroy()
{
    ReleaseResources(true);
}

void BufferRuntime::AbortLocal()
{
    if (!shmem_) return;
    shmem_->AbortLocal();
    // The SDK reclaimed the whole symmetric heap. aclshmem_free is collective.
    dispatch_output_control_ = nullptr;
    comm_meta_ptr_ = nullptr;
    workspace_ptr_ = nullptr;
    initialized_ = false;
    shmem_.reset();
}

bool BufferRuntime::LocalAbortStarted() const
{
    return shmem_ && shmem_->LocalAbortStarted();
}

void BufferRuntime::AbortHostWait()
{
    // No instance mutex, device call or synchronization: callable by a stop thread.
    notify_host_wait_->Abort();
}

void BufferRuntime::AbortInitialization()
{
    ReleaseResources(false);
}

std::vector<std::string> BufferRuntime::MteMappingErrors() const
{
    deepep::InstanceLock lock(deepep::instance_mutex());
    deepep::select_instance(shmem_->InstanceId());
    RequireShmem();
    TORCH_CHECK(data_op_engine_type_ == ACLSHMEM_DATA_OP_MTE, "mapping preflight requires MTE-only transport");
    std::vector<std::string> errors;
    for (int peer = 0; peer < num_ranks_; ++peer) {
        const auto check = [&](void* local, std::size_t bytes, const char* region) {
            const auto error = MteMappingError(aclshmem_ptr(local, peer), bytes);
            if (!error.empty()) {
                errors.push_back("peer " + std::to_string(peer) + " " + region + ": " + error);
            }
        };
        check(comm_meta_ptr_, kCommMetaBytes, "metadata");
        if (num_bytes_ > 0) {
            check(workspace_ptr_, static_cast<std::size_t>(num_bytes_), "workspace");
        }
    }
    return errors;
}

void BufferRuntime::ReleaseResources(bool synchronize)
{
    if (shmem_ == nullptr) return;
    TORCH_CHECK(!shmem_->LocalAbortStarted(), "cannot collectively release a locally aborted Buffer");
    if (initialized_) {
        if (synchronize) shmem_->Barrier();
        FreeResources();
        initialized_ = false;
    }
    // Explicit teardown must propagate finalize errors. Otherwise the noexcept
    // destructor can hide a failed cleanup and Python would start a new runtime.
    if (synchronize) shmem_->DestroyAfterBarrier();
    shmem_.reset();
}

int64_t BufferRuntime::CommMetaPtr() const
{
    if (!IsInitialized() || comm_meta_ptr_ == nullptr) {
        throw std::runtime_error("communication metadata is not available");
    }
    return reinterpret_cast<int64_t>(comm_meta_ptr_);
}

int64_t BufferRuntime::WorkspacePtr() const
{
    if (!IsInitialized() || (num_bytes_ > 0 && workspace_ptr_ == nullptr)) {
        throw std::runtime_error("communication workspace is not available");
    }
    return reinterpret_cast<int64_t>(workspace_ptr_);
}

int64_t BufferRuntime::Rank() const
{
    return rank_;
}

int64_t BufferRuntime::NumRanks() const
{
    return num_ranks_;
}

int64_t BufferRuntime::NumBytes() const
{
    return num_bytes_;
}

int64_t BufferRuntime::LocalMemSize() const
{
    return local_mem_size_;
}

int64_t BufferRuntime::NumDeviceAiv() const
{
    return num_device_aiv_;
}

std::string BufferRuntime::Transport() const
{
    return transport_;
}

int64_t BufferRuntime::DataOpEngineType() const
{
    return data_op_engine_type_;
}

bool BufferRuntime::LowLatencyMode() const
{
    return low_latency_mode_;
}

bool BufferRuntime::Use1gHugePages() const
{
    return use_1g_huge_pages_;
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor>
BufferRuntime::AllocateDispatchLayout(torch::Tensor topk_idx, int64_t num_experts,
                                      c10::optional<int64_t> allocation_stream_id)
{
    return ascend_deepep::ops::GetDispatchLayout(topk_idx, num_experts, static_cast<int>(rank_),
                                                 static_cast<int>(num_ranks_), static_cast<int>(num_device_aiv_), 0,
                                                 allocation_stream_id, true);
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor> BufferRuntime::GetDispatchLayout(
    torch::Tensor topk_idx, int64_t num_experts, c10::optional<int64_t> allocation_stream_id)
{
    return ascend_deepep::ops::GetDispatchLayout(topk_idx, num_experts, static_cast<int>(rank_),
                                                 static_cast<int>(num_ranks_), static_cast<int>(num_device_aiv_),
                                                 RequireShmem().FftsAddr(), allocation_stream_id);
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor>
BufferRuntime::GetDispatchLayoutV2Simt(torch::Tensor topk_idx, int64_t num_experts, int64_t num_aiv,
                                       c10::optional<int64_t> allocation_stream_id)
{
    TORCH_CHECK(num_aiv > 0, "V2 SIMT layout requires resolved num_sms");
    return ascend_deepep::ops::GetDispatchLayout(topk_idx, num_experts, static_cast<int>(rank_),
                                                 static_cast<int>(num_ranks_), static_cast<int>(num_device_aiv_),
                                                 RequireShmem().FftsAddr(), allocation_stream_id, false, num_aiv);
}

BufferRuntime::FreshDispatchHostResult BufferRuntime::IntranodeDispatchFromTopk(
    torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_idx,
    c10::optional<torch::Tensor> topk_weights, int64_t num_experts, int64_t expert_alignment, int64_t num_worst_tokens,
    int64_t num_aiv, int64_t num_max_nvl_chunked_send_tokens, int64_t num_max_nvl_chunked_recv_tokens,
    c10::optional<int64_t> allocation_stream_id, c10::optional<int64_t> num_max_tokens_per_rank,
    int64_t udma_peers_per_worker, int64_t udma_wqes_per_visit, bool defer_public_expert_prefix,
    const std::vector<int64_t>& launch_plan, bool simt_layout, int64_t notify_num_aiv)
{
    TORCH_CHECK(notify_num_aiv >= 0 && notify_num_aiv <= num_device_aiv_,
                "notify_num_aiv must be zero or within the device AIV core count");
    TORCH_CHECK(num_aiv >= 8 && num_aiv <= num_device_aiv_, "fresh dispatch requires resolved device AIV cores");
    // Same layout kernels and allocation policy as the two-call path. Keep all
    // layout owners alive through notify/dispatch submission without a Python
    // round trip. This is Host entry composition, not device-kernel fusion.
    auto layout = simt_layout ? GetDispatchLayoutV2Simt(topk_idx, num_experts, num_aiv, allocation_stream_id)
                              : GetDispatchLayout(topk_idx, num_experts, allocation_stream_id);
    std::vector<torch::Tensor> public_handle;
    auto result = ascend_deepep::ops::Dispatch(
        x, x_scales, topk_idx, topk_weights, std::get<0>(layout), std::get<3>(layout), std::get<2>(layout), 0,
        c10::nullopt, c10::nullopt, expert_alignment, num_worst_tokens, num_aiv, num_max_nvl_chunked_send_tokens,
        num_max_nvl_chunked_recv_tokens, static_cast<int>(rank_), static_cast<int>(num_ranks_),
        static_cast<std::size_t>(num_bytes_ > 0 ? num_bytes_ : kCommMetaBytes), notify_workspace_bytes_,
        symmetric_workspace_active_, (data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) != 0, RequireShmem(),
        KernelWorkspace(), allocation_stream_id, num_max_tokens_per_rank, udma_peers_per_worker, udma_wqes_per_visit,
        c10::nullopt, &public_handle, defer_public_expert_prefix, dispatch_output_control_, launch_plan, c10::nullopt,
        false, true, notify_num_aiv, compact_dispatch_workspace_);
    symmetric_workspace_active_ = true;
    return {result, public_handle, std::get<3>(layout)};
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>,
           std::vector<int64_t>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
BufferRuntime::IntranodeDispatch(torch::Tensor x, c10::optional<torch::Tensor> x_scales,
                                 c10::optional<torch::Tensor> topk_idx, c10::optional<torch::Tensor> topk_weights,
                                 c10::optional<torch::Tensor> num_tokens_per_rank, torch::Tensor is_token_in_rank,
                                 c10::optional<torch::Tensor> num_tokens_per_expert, int64_t cached_num_recv_tokens,
                                 c10::optional<torch::Tensor> cached_rank_prefix_matrix,
                                 c10::optional<torch::Tensor> cached_channel_prefix_matrix, int64_t expert_alignment,
                                 int64_t num_worst_tokens, int64_t num_aiv, int64_t num_max_nvl_chunked_send_tokens,
                                 int64_t num_max_nvl_chunked_recv_tokens, bool zero_copy,
                                 c10::optional<int64_t> allocation_stream_id,
                                 c10::optional<int64_t> num_max_tokens_per_rank, int64_t udma_peers_per_worker,
                                 int64_t udma_wqes_per_visit, const std::vector<int64_t>& launch_plan)
{
    auto result = IntranodeDispatchWithPlan(x, x_scales, topk_idx, topk_weights, num_tokens_per_rank, is_token_in_rank,
                                            num_tokens_per_expert, cached_num_recv_tokens, cached_rank_prefix_matrix,
                                            cached_channel_prefix_matrix, expert_alignment, num_worst_tokens, num_aiv,
                                            num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens, zero_copy,
                                            allocation_stream_id, num_max_tokens_per_rank, udma_peers_per_worker,
                                            udma_wqes_per_visit, c10::nullopt, launch_plan);
    return {std::get<0>(result), std::get<1>(result), std::get<2>(result), std::get<3>(result), std::get<4>(result),
            std::get<5>(result), std::get<6>(result), std::get<7>(result), std::get<8>(result), std::get<9>(result)};
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>,
           std::vector<int64_t>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           c10::optional<torch::Tensor>>
BufferRuntime::IntranodeDispatchWithPlan(
    torch::Tensor x, c10::optional<torch::Tensor> x_scales, c10::optional<torch::Tensor> topk_idx,
    c10::optional<torch::Tensor> topk_weights, c10::optional<torch::Tensor> num_tokens_per_rank,
    torch::Tensor is_token_in_rank, c10::optional<torch::Tensor> num_tokens_per_expert, int64_t cached_num_recv_tokens,
    c10::optional<torch::Tensor> cached_rank_prefix_matrix, c10::optional<torch::Tensor> cached_channel_prefix_matrix,
    int64_t expert_alignment, int64_t num_worst_tokens, int64_t num_aiv, int64_t num_max_nvl_chunked_send_tokens,
    int64_t num_max_nvl_chunked_recv_tokens, bool /*zero_copy*/, c10::optional<int64_t> allocation_stream_id,
    c10::optional<int64_t> num_max_tokens_per_rank, int64_t udma_peers_per_worker, int64_t udma_wqes_per_visit,
    c10::optional<torch::Tensor> cached_dispatch_plan, const std::vector<int64_t>& launch_plan,
    c10::optional<torch::Tensor> cached_send_head, bool allow_omit_topk_output, int64_t notify_num_aiv)
{
    TORCH_CHECK(notify_num_aiv >= 0 && notify_num_aiv <= num_device_aiv_,
                "notify_num_aiv must be zero or within the device AIV core count");
    TORCH_CHECK((num_aiv == 0 || num_aiv >= 8) && num_aiv <= num_device_aiv_,
                "dispatch communication num_aiv must be zero or >=8 and must not exceed the device AIV core count ",
                num_device_aiv_, ", got ", num_aiv);
    auto result = ascend_deepep::ops::Dispatch(
        x, x_scales, topk_idx, topk_weights, num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert,
        cached_num_recv_tokens, cached_rank_prefix_matrix, cached_channel_prefix_matrix, expert_alignment,
        num_worst_tokens, num_aiv, num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens,
        static_cast<int>(rank_), static_cast<int>(num_ranks_),
        static_cast<std::size_t>(num_bytes_ > 0 ? num_bytes_ : kCommMetaBytes), notify_workspace_bytes_,
        symmetric_workspace_active_, (data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) != 0, RequireShmem(),
        KernelWorkspace(), allocation_stream_id, num_max_tokens_per_rank, udma_peers_per_worker, udma_wqes_per_visit,
        cached_dispatch_plan, nullptr, false, dispatch_output_control_, launch_plan, cached_send_head,
        allow_omit_topk_output, false, notify_num_aiv, compact_dispatch_workspace_);
    symmetric_workspace_active_ = true;
    return result;
}

std::tuple<std::tuple<torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>,
                      c10::optional<torch::Tensor>, std::vector<int64_t>, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>>,
           std::vector<torch::Tensor>>
BufferRuntime::IntranodeDispatchWithHandle(
    torch::Tensor x, c10::optional<torch::Tensor> x_scales, c10::optional<torch::Tensor> topk_idx,
    c10::optional<torch::Tensor> topk_weights, c10::optional<torch::Tensor> num_tokens_per_rank,
    torch::Tensor is_token_in_rank, c10::optional<torch::Tensor> num_tokens_per_expert, int64_t cached_num_recv_tokens,
    c10::optional<torch::Tensor> cached_rank_prefix_matrix, c10::optional<torch::Tensor> cached_channel_prefix_matrix,
    int64_t expert_alignment, int64_t num_worst_tokens, int64_t num_aiv, int64_t num_max_nvl_chunked_send_tokens,
    int64_t num_max_nvl_chunked_recv_tokens, bool /*zero_copy*/, c10::optional<int64_t> allocation_stream_id,
    c10::optional<int64_t> num_max_tokens_per_rank, int64_t udma_peers_per_worker, int64_t udma_wqes_per_visit,
    c10::optional<torch::Tensor> cached_dispatch_plan, bool defer_public_expert_prefix,
    const std::vector<int64_t>& launch_plan, int64_t notify_num_aiv)
{
    TORCH_CHECK(notify_num_aiv >= 0 && notify_num_aiv <= num_device_aiv_,
                "notify_num_aiv must be zero or within the device AIV core count");
    TORCH_CHECK((num_aiv == 0 || num_aiv >= 8) && num_aiv <= num_device_aiv_,
                "dispatch communication num_aiv must be zero or >=8 and must not exceed the device AIV core count ",
                num_device_aiv_, ", got ", num_aiv);
    std::vector<torch::Tensor> public_handle;
    auto result = ascend_deepep::ops::Dispatch(
        x, x_scales, topk_idx, topk_weights, num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert,
        cached_num_recv_tokens, cached_rank_prefix_matrix, cached_channel_prefix_matrix, expert_alignment,
        num_worst_tokens, num_aiv, num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens,
        static_cast<int>(rank_), static_cast<int>(num_ranks_),
        static_cast<std::size_t>(num_bytes_ > 0 ? num_bytes_ : kCommMetaBytes), notify_workspace_bytes_,
        symmetric_workspace_active_, (data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) != 0, RequireShmem(),
        KernelWorkspace(), allocation_stream_id, num_max_tokens_per_rank, udma_peers_per_worker, udma_wqes_per_visit,
        cached_dispatch_plan, &public_handle, defer_public_expert_prefix, dispatch_output_control_, launch_plan,
        c10::nullopt, false, false, notify_num_aiv, compact_dispatch_workspace_);
    symmetric_workspace_active_ = true;
    return {result, public_handle};
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> BufferRuntime::IntranodeCombine(
    torch::Tensor x, c10::optional<torch::Tensor> topk_weights, c10::optional<torch::Tensor> bias_0,
    c10::optional<torch::Tensor> bias_1, torch::Tensor src_idx, torch::Tensor rank_prefix_matrix,
    torch::Tensor channel_prefix_matrix, torch::Tensor send_head, int64_t num_aiv,
    int64_t num_max_nvl_chunked_send_tokens, int64_t num_max_nvl_chunked_recv_tokens,
    c10::optional<int64_t> allocation_stream_id, c10::optional<int64_t> num_max_tokens_per_rank,
    int64_t udma_peers_per_worker, int64_t udma_wqes_per_visit, const std::vector<int64_t>& launch_plan)
{
    TORCH_CHECK((num_aiv == 0 || num_aiv >= 8) && num_aiv <= num_device_aiv_,
                "combine communication num_aiv must be zero or >=8 and must not exceed the device AIV core count ",
                num_device_aiv_, ", got ", num_aiv);
    auto result = ascend_deepep::ops::Combine(
        x, topk_weights, bias_0, bias_1, src_idx, rank_prefix_matrix, channel_prefix_matrix, send_head, num_aiv,
        num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens, static_cast<int>(rank_),
        static_cast<int>(num_ranks_), static_cast<std::size_t>(num_bytes_ > 0 ? num_bytes_ : kCommMetaBytes),
        notify_workspace_bytes_, (data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) != 0, RequireShmem(), KernelWorkspace(),
        allocation_stream_id, num_max_tokens_per_rank, udma_peers_per_worker, udma_wqes_per_visit, nullptr,
        c10::nullopt, c10::nullopt, {}, c10::nullopt, c10::nullopt, 0, 0, launch_plan);
    symmetric_workspace_active_ = true;
    return result;
}

c10::intrusive_ptr<ascend_deepep::ops::CombineEpilogue> BufferRuntime::BeginCombine(
    torch::Tensor x, c10::optional<torch::Tensor> topk_weights, c10::optional<torch::Tensor> bias_0,
    c10::optional<torch::Tensor> bias_1, torch::Tensor src_idx, torch::Tensor rank_prefix_matrix,
    torch::Tensor channel_prefix_matrix, torch::Tensor send_head, int64_t num_aiv,
    int64_t num_max_nvl_chunked_send_tokens, int64_t num_max_nvl_chunked_recv_tokens,
    c10::optional<int64_t> allocation_stream_id, c10::optional<int64_t> num_max_tokens_per_rank,
    int64_t udma_peers_per_worker, int64_t udma_wqes_per_visit, c10::optional<torch::Tensor> expanded_x,
    c10::optional<torch::Tensor> single_source_slots, c10::optional<torch::Tensor> early_unpermute_map,
    int64_t pipeline_chunk_tokens, int64_t reduce_num_aiv, const std::vector<int64_t>& launch_plan,
    c10::optional<torch::Tensor> send_channel_prefix_matrix)
{
    TORCH_CHECK(reduce_num_aiv >= 0 && reduce_num_aiv <= num_device_aiv_,
                "reduce_num_aiv must be between zero and the device AIV count");
    TORCH_CHECK((num_aiv == 0 || num_aiv >= 8) && num_aiv <= num_device_aiv_,
                "combine communication num_aiv must be zero or >=8 and must not exceed the device AIV core count ",
                num_device_aiv_, ", got ", num_aiv);
    TORCH_CHECK(pipeline_chunk_tokens == 0 || pipeline_chunk_tokens == 32 || pipeline_chunk_tokens == 64,
                "unpermute pipeline chunk must be 0, 32 or 64");
    TORCH_CHECK(!pipeline_chunk_tokens || (RequireShmem().QpsPerWorker() == 1 && early_unpermute_map.has_value() &&
                                           (!RequireShmem().TokenSchedule() || (num_aiv == 32 && num_ranks_ <= 8)) &&
                                           (num_aiv == 32 || num_aiv == 64)),
                "unpermute pipeline requires expanded peer-schedule UDMA with 32/64 AIV");
    const auto original_values = topk_weights;
    std::function<void()> unpermute;
    if (early_unpermute_map.has_value()) {
        TORCH_CHECK((data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) != 0 && expanded_x.has_value() &&
                        single_source_slots.has_value(),
                    "early unpermute requires the expanded single-source UDMA path");
        TORCH_CHECK(x.is_same(*expanded_x), "early unpermute must consume the original expanded tensor");
        // Preserve the dispatch-sized pre-unpermute when communication cores change.
        auto plan = ascend_deepep::ops::PrepareUnpermute(x, c10::nullopt, topk_weights, *early_unpermute_map,
                                                         channel_prefix_matrix.size(1), RequireShmem().FftsAddr(),
                                                         allocation_stream_id, single_source_slots, rank_prefix_matrix,
                                                         static_cast<int>(rank_), static_cast<int>(num_ranks_));
        x = plan.x;
        topk_weights = plan.values;
        if (!pipeline_chunk_tokens) unpermute = std::move(plan.launch);
    }
    c10::intrusive_ptr<ascend_deepep::ops::CombineEpilogue> epilogue;
    ascend_deepep::ops::Combine(
        x, topk_weights, bias_0, bias_1, src_idx, rank_prefix_matrix, channel_prefix_matrix, send_head, num_aiv,
        num_max_nvl_chunked_send_tokens, num_max_nvl_chunked_recv_tokens, static_cast<int>(rank_),
        static_cast<int>(num_ranks_), static_cast<std::size_t>(num_bytes_ > 0 ? num_bytes_ : kCommMetaBytes),
        notify_workspace_bytes_, (data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) != 0, RequireShmem(), KernelWorkspace(),
        allocation_stream_id, num_max_tokens_per_rank, udma_peers_per_worker, udma_wqes_per_visit, &epilogue,
        expanded_x, single_source_slots, unpermute, pipeline_chunk_tokens ? early_unpermute_map : c10::nullopt,
        pipeline_chunk_tokens ? original_values : c10::nullopt, pipeline_chunk_tokens, reduce_num_aiv, launch_plan,
        send_channel_prefix_matrix);
    symmetric_workspace_active_ = true;
    epilogue->SetOwner(c10::intrusive_ptr<BufferRuntime>::reclaim_copy(this));
    return epilogue;
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor,
           torch::Tensor>
BufferRuntime::Permute(torch::Tensor x, c10::optional<torch::Tensor> x_scales, c10::optional<torch::Tensor> topk_idx,
                       c10::optional<torch::Tensor> topk_weights, std::vector<int64_t> num_tokens_per_expert,
                       int64_t expert_alignment, int64_t cached_num_expanded_tokens,
                       c10::optional<torch::Tensor> cached_expert_offsets,
                       c10::optional<torch::Tensor> cached_actual_expert_counts,
                       c10::optional<torch::Tensor> cached_recv_to_expanded_idx, int64_t num_aiv,
                       c10::optional<int64_t> allocation_stream_id, c10::optional<torch::Tensor> public_expert_prefix,
                       c10::optional<torch::Tensor> public_src_metadata,
                       c10::optional<torch::Tensor> single_source_slots)
{
    num_aiv = num_aiv == 0 ? std::min(num_device_aiv_, ascend_deepep::platform::kMaxNumAiv) : num_aiv;
    TORCH_CHECK(num_aiv <= num_device_aiv_, "permute num_aiv must not exceed the device AIV core count ",
                num_device_aiv_, ", got ", num_aiv);
    return ascend_deepep::ops::Permute(x, x_scales, topk_idx, topk_weights, std::move(num_tokens_per_expert),
                                       expert_alignment, cached_num_expanded_tokens, cached_expert_offsets,
                                       cached_actual_expert_counts, cached_recv_to_expanded_idx, num_aiv,
                                       RequireShmem().FftsAddr(), allocation_stream_id, public_expert_prefix,
                                       public_src_metadata, single_source_slots);
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> BufferRuntime::Unpermute(
    torch::Tensor x, c10::optional<torch::Tensor> topk_weights, c10::optional<torch::Tensor> expanded_values,
    torch::Tensor recv_to_expanded_idx, int64_t num_aiv, c10::optional<int64_t> allocation_stream_id,
    c10::optional<torch::Tensor> single_source_slots, c10::optional<torch::Tensor> rank_prefix_matrix)
{
    num_aiv = num_aiv == 0 ? std::min(num_device_aiv_, ascend_deepep::platform::kMaxNumAiv) : num_aiv;
    TORCH_CHECK(num_aiv <= num_device_aiv_, "unpermute num_aiv must not exceed the device AIV core count ",
                num_device_aiv_, ", got ", num_aiv);
    return ascend_deepep::ops::Unpermute(x, topk_weights, expanded_values, recv_to_expanded_idx, num_aiv,
                                         RequireShmem().FftsAddr(), allocation_stream_id, single_source_slots,
                                         rank_prefix_matrix, static_cast<int>(rank_), static_cast<int>(num_ranks_));
}

void BufferRuntime::ElasticBarrier(int64_t num_aiv)
{
    // The shared team barrier uses SHMEM sync-pool signals, not UDMA queues.
    // It is also valid for the shared-Jetty backend of ElasticBuffer.
    TORCH_CHECK(num_aiv > 0 && num_aiv <= num_device_aiv_, "elastic barrier num_aiv must be in (0, ", num_device_aiv_,
                "]");
    LaunchElasticBarrierKernel(num_aiv, RequireShmem().FftsAddr(), RequireShmem().InstanceId());
}

void BufferRuntime::AllocateCommMeta()
{
    deepep::InstanceLock lock(deepep::instance_mutex());
    deepep::select_instance(shmem_->InstanceId());
    comm_meta_ptr_ = aclshmem_malloc(kCommMetaBytes);
    if (comm_meta_ptr_ == nullptr) {
        throw std::runtime_error("aclshmem_malloc failed for the 2 MiB communication metadata slot");
    }
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(comm_meta_ptr_, kCommMetaBytes, 0, kCommMetaBytes));
    if (transport_ == "udma") {
        const auto bytes = ascend_deepep::udma::OutputControlBytes(static_cast<uint32_t>(num_ranks_));
        dispatch_output_control_ = aclshmem_malloc(bytes);
        TORCH_CHECK(dispatch_output_control_ != nullptr, "aclshmem_malloc failed for dispatch output addresses");
        ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(dispatch_output_control_, bytes, 0, bytes));
    }
}

void BufferRuntime::AllocateWorkspace()
{
    deepep::InstanceLock lock(deepep::instance_mutex());
    deepep::select_instance(shmem_->InstanceId());
    if (num_bytes_ == 0) {
        return;
    }
    if (use_1g_huge_pages_) {
        // This is the translated symmetric address of descriptor 0, not the caller-mapped source VA.
        workspace_ptr_ = shmem_->WorkspacePtr();
        return;
    }
    workspace_ptr_ = aclshmem_malloc(static_cast<uint64_t>(num_bytes_));
    if (workspace_ptr_ == nullptr) {
        throw std::runtime_error("aclshmem_malloc failed for the requested communication workspace");
    }
}

void BufferRuntime::FreeResources()
{
    deepep::InstanceLock lock(deepep::instance_mutex());
    deepep::select_instance(shmem_->InstanceId());
    if (workspace_ptr_ != nullptr) {
        if (!use_1g_huge_pages_) {
            aclshmem_free(workspace_ptr_);
        }
        workspace_ptr_ = nullptr;
    }
    if (comm_meta_ptr_ != nullptr) {
        if (dispatch_output_control_ != nullptr) {
            aclshmem_free(dispatch_output_control_);
            dispatch_output_control_ = nullptr;
        }
        aclshmem_free(comm_meta_ptr_);
        comm_meta_ptr_ = nullptr;
    }
}

void BufferRuntime::DestroyNoThrow() noexcept
{
    try {
        ReleaseResources(false);
    } catch (...) {
        // Destructors must not throw while Python or torch is finalizing.
    }
}

ShmemInstance& BufferRuntime::RequireShmem() const
{
    if (!IsInitialized() || shmem_ == nullptr) {
        throw std::runtime_error("Buffer runtime is not initialized");
    }
    return *shmem_;
}

void* BufferRuntime::KernelWorkspace() const
{
    if (!IsInitialized()) {
        throw std::runtime_error("Buffer runtime is not initialized");
    }
    if (workspace_ptr_ != nullptr) {
        return workspace_ptr_;
    }
    if (comm_meta_ptr_ != nullptr) {
        return comm_meta_ptr_;
    }
    throw std::runtime_error("communication workspace is not available");
}

}  // namespace ascend_deepep::runtime
