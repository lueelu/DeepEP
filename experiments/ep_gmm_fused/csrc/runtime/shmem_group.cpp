/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include "shmem_group.hpp"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <limits>

#include <acl/acl.h>
#include "shmem_init.h"

namespace deepep::ep_gmm_fused {
namespace {

constexpr uint32_t kDefaultGroupSize = CATCCOS_HIERARCHICAL_GROUP_SIZE;
constexpr uint32_t kMaxWorldSize = 32;
constexpr uint64_t kHeapAlignment = 2ULL * 1024 * 1024;
constexpr uint64_t kHeapReserve = 16ULL * 1024 * 1024;
constexpr uint32_t kTimeout = 60;
constexpr char kGroupFailed[] = "SHMEM setup or execution failed; restart the distributed job";

uint64_t SelectHeapBytes(int64_t requested)
{
    const uint64_t withReserve = static_cast<uint64_t>(requested) + kHeapReserve;
    const uint64_t rounded = (withReserve + kHeapAlignment - 1) / kHeapAlignment * kHeapAlignment;
    TORCH_CHECK(rounded <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "requested workspace exceeds the SHMEM heap range");
    return rounded;
}

void Bootstrap(const ShmemGroupConfig& config, const std::string& endpoint, const std::vector<int64_t>& uid,
               bool& started)
{
    aclshmemx_init_attr_t attributes{};
    // Both SDK bootstrap modes can borrow this pointer through attributes.comm_args.
    aclshmemx_uniqueid_t uniqueId{};
    auto mode = ACLSHMEMX_INIT_WITH_DEFAULT;
    const auto heapBytes = static_cast<int64_t>(config.heapBytes);
    if (uid.empty()) {
        // The pinned SDK's DEFAULT bootstrap parses a tcp:// URI.
        const auto address = endpoint.rfind("tcp://", 0) == 0 ? endpoint : "tcp://" + endpoint;
        TORCH_CHECK(!endpoint.empty() && address.size() < sizeof(attributes.ip_port) &&
                        endpoint.find('\0') == std::string::npos,
                    "invalid SHMEM bootstrap endpoint");
        TORCH_CHECK(set_attr(config.rank, config.worldSize, heapBytes, address.c_str(), &attributes, &uniqueId) ==
                        ACLSHMEM_SUCCESS,
                    "failed to configure the SHMEM bootstrap endpoint");
    } else {
        TORCH_CHECK(uid.size() == sizeof(uniqueId), "invalid SHMEM unique ID size");
        auto* bytes = reinterpret_cast<uint8_t*>(&uniqueId);
        for (size_t i = 0; i < uid.size(); ++i) {
            TORCH_CHECK(uid[i] >= 0 && uid[i] <= 255, "SHMEM unique ID byte out of range");
            bytes[i] = static_cast<uint8_t>(uid[i]);
        }
        TORCH_CHECK(aclshmemx_set_attr_uniqueid_args(config.rank, config.worldSize, heapBytes, &uniqueId,
                                                     &attributes) == ACLSHMEM_SUCCESS,
                    "failed to configure the SHMEM unique ID");
        mode = ACLSHMEMX_INIT_WITH_UNIQUEID;
    }

    TORCH_CHECK(aclshmemx_init_status() == ACLSHMEM_STATUS_NOT_INITIALIZED,
                "another SHMEM runtime exists in this process");
    const bool crossGroup = config.worldSize > config.ranksPerNode;
    TORCH_CHECK(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, config.lanes) == ACLSHMEM_SUCCESS,
                "failed to configure SHMEM UDMA QPs");
    if (crossGroup) {
        TORCH_CHECK(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, config.lanes) == ACLSHMEM_SUCCESS,
                    "failed to configure SHMEM RoCE QPs");
    }
    attributes.option_attr.data_op_engine_type =
        crossGroup ? static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_ROCE)
                   : ACLSHMEM_DATA_OP_UDMA;
    attributes.option_attr.shm_init_timeout = kTimeout;
    attributes.option_attr.shm_create_timeout = kTimeout;
    attributes.option_attr.control_operation_timeout = kTimeout;
    attributes.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;

    // From here, a failure can leave peers inside SHMEM.
    started = true;
    TORCH_CHECK(aclshmemx_init_attr(mode, &attributes) == ACLSHMEM_SUCCESS, "SHMEM initialization failed");

    for (uint32_t peer = 0; peer < config.worldSize; ++peer) {
        if (peer == config.rank || peer / config.ranksPerNode != config.rank / config.ranksPerNode) {
            continue;
        }
        for (uint32_t qp = 0; qp < config.lanes; ++qp) {
            aclshmemx_net_layer_t layer{};
            const int status = aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, peer, static_cast<int>(qp), &layer);
            TORCH_CHECK(status == ACLSHMEM_SUCCESS, "rank ", config.rank, " has no UDMA route to local peer ", peer,
                        " QP ", qp, ": ", status);
        }
    }
}

c10::Device AnchorDevice(const at::Tensor& anchor)
{
    TORCH_CHECK(anchor.defined() && anchor.device().type() == c10::DeviceType::PrivateUse1,
                "device_anchor must be an NPU tensor");
    return anchor.device();
}

void InitializeShmemGroup(const at::Tensor& anchor, int64_t rank, int64_t worldSize, int64_t lanes, int64_t heapBytes,
                          const std::string& endpoint, const std::vector<int64_t>& uid, int64_t groupSize)
{
    const auto device = AnchorDevice(anchor);
    const c10::OptionalDeviceGuard guard(device);
    ShmemGroup::Instance().Initialize(device.index(), rank, worldSize, lanes, heapBytes, endpoint, uid, groupSize);
}

void DestroyShmemGroup(const at::Tensor& anchor)
{
    const auto device = AnchorDevice(anchor);
    const c10::OptionalDeviceGuard guard(device);
    ShmemGroup::Instance().Destroy(device.index());
}

}  // namespace

ShmemGroup& ShmemGroup::Instance()
{
    static ShmemGroup group;
    return group;
}

uint32_t ShmemGroup::MaxWorldSize()
{
    return std::min(kMaxWorldSize, 2U * kDefaultGroupSize);
}

void ShmemGroup::Initialize(int32_t device, int64_t rank, int64_t worldSize, int64_t lanes, int64_t heapBytes,
                            const std::string& endpoint, const std::vector<int64_t>& uid, int64_t groupSize)
{
    auto lock = Lock();
    TORCH_CHECK(!poisoned_, kGroupFailed);
    TORCH_CHECK(!initialized_, "SHMEM group is already initialized");
    TORCH_CHECK(worldSize >= 2 && worldSize <= kMaxWorldSize && rank >= 0 && rank < worldSize,
                "invalid SHMEM topology");
    if (groupSize == 0) groupSize = kDefaultGroupSize;
    TORCH_CHECK(groupSize >= 1 && groupSize <= 32 && worldSize <= 2 * groupSize, "invalid SHMEM rank group size");
    TORCH_CHECK(lanes >= 1 && lanes <= 4, "SHMEM lanes must be in [1, 4]");
    TORCH_CHECK(heapBytes > 0, "SHMEM heap_size must be positive");
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(soc != nullptr && std::string(soc).rfind("Ascend950", 0) == 0,
                "this SHMEM group is supported only on Ascend950");

    ShmemGroupConfig config{device,
                            static_cast<uint32_t>(rank),
                            static_cast<uint32_t>(worldSize),
                            static_cast<uint32_t>(groupSize),
                            static_cast<uint32_t>(lanes),
                            SelectHeapBytes(heapBytes),
                            0};
    Bootstrap(config, endpoint, uid, poisoned_);
    config.fftsAddress = shmemx_get_ffts_config();
    config_ = config;
    initialized_ = true;
    poisoned_ = false;
}

void ShmemGroup::Destroy(int32_t device)
{
    auto lock = Lock();
    TORCH_CHECK(!poisoned_, kGroupFailed);
    if (!initialized_) {
        return;
    }
    TORCH_CHECK(device == config_.device, "SHMEM group is bound to a different NPU");
    poisoned_ = true;
    for (auto cleanup : cleanups_) {
        cleanup();
    }
    TORCH_CHECK(aclshmem_finalize() == ACLSHMEM_SUCCESS, "SHMEM finalization failed");
    cleanups_.clear();
    initialized_ = false;
    poisoned_ = false;
}

std::unique_lock<std::mutex> ShmemGroup::Lock()
{
    return std::unique_lock<std::mutex>(mutex_);
}

const ShmemGroupConfig& ShmemGroup::GetConfig(int32_t device) const
{
    TORCH_CHECK(!poisoned_, kGroupFailed);
    TORCH_CHECK(initialized_, "SHMEM group is not initialized; call init_shmem_group() first");
    TORCH_CHECK(device == config_.device, "SHMEM group is bound to a different NPU");
    return config_;
}

void ShmemGroup::MarkFailed()
{
    poisoned_ = true;
}

void ShmemGroup::RegisterCleanup(void (*cleanup)())
{
    cleanups_.push_back(cleanup);
}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def(
        "_initialize_shmem_group(Tensor device_anchor, int rank, int world_size, int lanes, int heap_size, "
        "str endpoint, int[] uid, int group_size=0) -> ()",
        &InitializeShmemGroup);
    m.def("_destroy_shmem_group(Tensor device_anchor) -> ()", &DestroyShmemGroup);
    m.def("_shmem_group_size() -> int", []() -> int64_t { return kDefaultGroupSize; });
}

}  // namespace deepep::ep_gmm_fused
