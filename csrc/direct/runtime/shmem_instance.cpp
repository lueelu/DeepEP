#include "shmem_instance.h"
#include "runtime/instances.hpp"
#include "runtime/instance_endpoint.hpp"
#include "runtime/kernel_trace.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <exception>
#include <limits>
#include <mutex>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "shmem.h"
#include "common/udma_schedule.h"
#include "common/check.h"
#include "common/types.h"

namespace {

constexpr uint64_t kDeviceLargePageBytes = 2ULL * 1024ULL * 1024ULL;
constexpr uint64_t kDeviceHugePage1gBytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr uint32_t kUdmaQpCount = 2;
constexpr uint64_t kMicrosecondsPerSecond = 1000000;
aclshmemx_uniqueid_t g_default_flag_uid{};
std::map<uint32_t, std::string> bootstrap_keys;

uint32_t ValidateInitTimeoutSeconds(int64_t seconds)
{
    constexpr uint32_t max_seconds = std::numeric_limits<uint32_t>::max() / 1000U;
    TORCH_CHECK(seconds >= 1 && seconds <= max_seconds, "shmem_init_timeout_secs must be in [1, ", max_seconds,
                "] seconds");
    return static_cast<uint32_t>(seconds);
}

uint32_t ReadTimeoutSeconds(const char* name, uint32_t default_seconds,
                            uint32_t max_seconds = std::numeric_limits<uint32_t>::max())
{
    const char* value = std::getenv(name);
    if (value == nullptr) return default_seconds;

    uint32_t seconds = 0;
    const char* end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, seconds);
    TORCH_CHECK(result.ec == std::errc{} && result.ptr == end && seconds > 0 && seconds <= max_seconds, name,
                " must be a positive integer number of seconds in [1, ", max_seconds, "]");
    return seconds;
}

void FillInitAttributes(int rank, int world_size, uint64_t local_mem_size, const std::string& ip_port,
                        int64_t data_op_engine_type, aclshmemx_init_attr_t* attributes)
{
    if (attributes == nullptr) {
        throw std::invalid_argument("attributes must not be null");
    }
    const std::size_t ip_len = std::min(ip_port.size(), static_cast<std::size_t>(ACLSHMEM_MAX_IP_PORT_LEN - 1));
    std::copy_n(ip_port.data(), ip_len, attributes->ip_port);
    attributes->ip_port[ip_len] = '\0';

    attributes->my_pe = rank;
    attributes->n_pes = world_size;
    attributes->local_mem_size = local_mem_size;
    // Preserve the SDK's layout version so it reads runtime_config.
    attributes->option_attr.data_op_engine_type = static_cast<data_op_engine_type_t>(data_op_engine_type);
    attributes->comm_args = reinterpret_cast<void*>(&g_default_flag_uid);
}

}  // namespace

std::vector<int64_t> GetShmemUniqueId()
{
    deepep::InstanceLock lock(deepep::instance_mutex());
    aclshmemx_uniqueid_t uid{};
    ASCEND_DEEPEP_CHECK_SHMEM(aclshmemx_get_uniqueid(&uid));
    const auto* bytes = reinterpret_cast<const unsigned char*>(&uid);
    return {bytes, bytes + sizeof(uid)};
}

std::tuple<int64_t, std::vector<int64_t>> GetShmemBootstrap(const std::string& key)
{
    deepep::InstanceLock lock(deepep::instance_mutex());
    if (deepep_has_instances()) {
        if (bootstrap_keys.empty() || bootstrap_keys.begin()->second != key) return {-1, {}};
    } else if (aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
        return {-1, {}};
    }
    try {
        return {static_cast<int64_t>(deepep_next_instance()), {}};
    } catch (const std::runtime_error&) {
        return {-1, {}};
    }
}

ShmemInstance::ShmemInstance(int64_t rank, int64_t world_size, std::string ip_port)
    : ShmemInstance(rank, world_size, std::move(ip_port), ACLSHMEM_DATA_OP_MTE, false)
{
}

ShmemInstance::ShmemInstance(int64_t rank, int64_t world_size, std::string ip_port, int64_t data_op_engine_type,
                             bool use_1g_huge_pages, std::vector<int64_t> unique_id, std::string bootstrap_key,
                             bool shared_jetty, bool token_schedule, int64_t udma_dispatch_peer_order,
                             int64_t udma_combine_peer_order, int64_t udma_ranks_per_group,
                             int64_t udma_peers_per_group_per_worker, int64_t udma_workers_per_peer,
                             int64_t udma_qps_per_worker, bool auto_resources, std::string auto_qp_plans,
                             bool combine_notify, bool fused_layout_notify, int64_t shmem_init_timeout_secs)
    : combine_notify_(combine_notify),
      fused_layout_notify_(fused_layout_notify),
      shmem_init_timeout_secs_(ValidateInitTimeoutSeconds(shmem_init_timeout_secs)),
      rank_(static_cast<int>(rank)),
      world_size_(static_cast<int>(world_size)),
      local_mem_size_(0),
      workspace_size_(0),
      workspace_allocation_size_(0),
      ip_port_(std::move(ip_port)),
      unique_id_(std::move(unique_id)),
      bootstrap_key_(std::move(bootstrap_key)),
      data_op_engine_type_(data_op_engine_type),
      use_1g_huge_pages_(use_1g_huge_pages),
      shared_jetty_(shared_jetty && (data_op_engine_type & ACLSHMEM_DATA_OP_UDMA) != 0),
      token_schedule_(token_schedule),
      initialized_(false),
      acquired_global_runtime_(false),
      workspace_source_mapped_(false),
      workspace_handle_(nullptr),
      workspace_source_ptr_(nullptr),
      workspace_ptr_(nullptr),
      ffts_addr_(0)
{
    if (udma_dispatch_peer_order != 0 || udma_combine_peer_order != 0) {
        throw std::invalid_argument("only rank UDMA peer order is supported");
    }
    if (udma_ranks_per_group < 0 || udma_ranks_per_group > world_size ||
        (udma_ranks_per_group != 0 && world_size % udma_ranks_per_group != 0)) {
        throw std::invalid_argument("UDMA ranks_per_group must divide the EP group size");
    }
    if ((udma_ranks_per_group != 0) && (!shared_jetty_ || token_schedule_)) {
        throw std::invalid_argument("UDMA peer order/group size requires explicit shared-Jetty UDMA peer schedule");
    }
    dispatch_peer_order_ = static_cast<uint32_t>(udma_dispatch_peer_order);
    combine_peer_order_ = static_cast<uint32_t>(udma_combine_peer_order);
    ranks_per_group_ = static_cast<uint32_t>(udma_ranks_per_group);
    if (udma_workers_per_peer != 1 && udma_workers_per_peer != 2)
        throw std::invalid_argument("udma_workers_per_peer must be 1 or 2");
    if (udma_workers_per_peer != 1 && (!shared_jetty_ || token_schedule_))
        throw std::invalid_argument("multiple workers per peer require shared-Jetty UDMA peer schedule");
    workers_per_peer_ = static_cast<uint32_t>(udma_workers_per_peer);
    if (udma_qps_per_worker != 1 && udma_qps_per_worker != 2)
        throw std::invalid_argument("udma_qps_per_worker must be 1 or 2");
    if (udma_qps_per_worker != 1 && (workers_per_peer_ != 1 || !shared_jetty_ || token_schedule_))
        throw std::invalid_argument(
            "two QPs per worker require shared-Jetty UDMA peer schedule and one worker per peer");
    qps_per_worker_ = static_cast<uint32_t>(udma_qps_per_worker);
    const uint32_t qp_lanes = workers_per_peer_ * qps_per_worker_;
    if (ascend_deepep::udma::Workers(world_size, ascend_deepep::udma::kMaxRankPeers) * qp_lanes >
        ascend_deepep::udma::kQpCount)
        throw std::invalid_argument("no peer configuration fits the 32 sending QP limit");
    if (udma_peers_per_group_per_worker != 0)
        throw std::invalid_argument("peers per group per worker is no longer supported");
    peers_per_group_per_worker_ = static_cast<uint32_t>(udma_peers_per_group_per_worker);
    if (token_schedule_ && !shared_jetty_) {
        throw std::invalid_argument("token schedule requires shared-Jetty UDMA");
    }
    if (unique_id_.empty() == ip_port_.empty()) {
        throw std::invalid_argument("provide exactly one SHMEM endpoint or unique ID");
    }
    if (!unique_id_.empty() &&
        (unique_id_.size() != sizeof(aclshmemx_uniqueid_t) ||
         std::any_of(unique_id_.begin(), unique_id_.end(), [](int64_t b) { return b < 0 || b > 255; }))) {
        throw std::invalid_argument("invalid SHMEM unique ID bytes");
    }
    if (rank < 0 || rank > std::numeric_limits<int>::max() || world_size <= 0 ||
        world_size > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("rank/world_size is out of range");
    }
    if (rank_ < 0 || rank_ >= world_size_) {
        throw std::invalid_argument("invalid rank/world_size");
    }
    constexpr int64_t kValidEngineMask = (static_cast<int64_t>(ACLSHMEM_DATA_OP_MAX) << 1) - 1;
    if (data_op_engine_type_ <= 0 || (data_op_engine_type_ & ~kValidEngineMask) != 0) {
        throw std::invalid_argument("invalid CANN SHMEM data operation engine type");
    }
    auto_resources_ = auto_resources;
    if (auto_resources_ && (!shared_jetty_ || token_schedule_ || ranks_per_group_ == 0))
        throw std::invalid_argument("automatic launch plans require shared-Jetty peer resources and a fixed group");
    const char* tuning = std::getenv("DEEPEP_CLOS_TUNING_SESSION");
    tuning_session_ = tuning && std::strcmp(tuning, "1") == 0;
    if (tuning_session_ && (!shared_jetty_ || token_schedule_ || ranks_per_group_ == 0))
        throw std::invalid_argument("tuning session requires shared-Jetty peer scheduling and a fixed group size");
    // Python derives automatic reservations from the launch selector.
    // Tuning sessions retain the union needed for all supported candidates.
    if (!auto_qp_plans.empty() && !auto_resources_)
        throw std::invalid_argument("automatic QP plans require automatic launch resources");
    if (auto_resources_ && !tuning_session_) qp_plan_spec_ = auto_qp_plans;
    if (!qp_plan_spec_.empty()) {
        if (!(data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) || !shared_jetty_ || token_schedule_)
            throw std::invalid_argument("QP reservations require shared-Jetty UDMA peer scheduling");
        qp_reservation_ = ascend_deepep::udma::QpReservation(qp_plan_spec_, rank_, world_size_, ranks_per_group_);
    }
}

std::vector<int64_t> ShmemInstance::ConfigureTuning(int64_t dispatch_order, int64_t combine_order, int64_t group_peers,
                                                    int64_t workers, int64_t qps)
{
    deepep::InstanceLock lock(deepep::instance_mutex());
    if (!initialized_ || !tuning_session_ || auto_resources_ || !deepep_is_only_instance(instance_id_))
        throw std::runtime_error("configure_tuning requires one active tuning-session Buffer per process");
    // Validate before any collective or mutation. The benchmark agrees the
    // complete plan across ranks before entering this private interface.
    ShmemInstance candidate(rank_, world_size_, ip_port_, data_op_engine_type_, use_1g_huge_pages_, unique_id_,
                            bootstrap_key_, true, false, dispatch_order, combine_order, ranks_per_group_, group_peers,
                            workers, qps);
    ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeDevice());
    Barrier();
    dispatch_peer_order_ = candidate.dispatch_peer_order_;
    combine_peer_order_ = candidate.combine_peer_order_;
    peers_per_group_per_worker_ = candidate.peers_per_group_per_worker_;
    workers_per_peer_ = candidate.workers_per_peer_;
    qps_per_worker_ = candidate.qps_per_worker_;
    return {dispatch_peer_order_, combine_peer_order_, peers_per_group_per_worker_, workers_per_peer_, qps_per_worker_};
}

ShmemInstance::LaunchPlan ShmemInstance::ResolveLaunch(const std::vector<int64_t>& values, bool combine, int64_t peers,
                                                       int64_t visit, int64_t cores) const
{
    using namespace ascend_deepep::udma;
    if ((cores != 0 && cores < 8) || cores > 64 || cores % 2)
        throw std::invalid_argument("communication AIV count must be zero or even in [8, 64]");
    if (values.empty()) {
        if (peers < 1 || peers > kMaxRankPeers || !ValidPeers(peers) || visit < 4 || visit > 128 || !ValidVisit(visit))
            throw std::invalid_argument("invalid rank P or visit in manual UDMA launch");
        const auto order = combine ? combine_peer_order_ : dispatch_peer_order_;
        const auto p = uint32_t(peers);
        if (!qp_reservation_.Allows(order, p, workers_per_peer_, qps_per_worker_))
            throw std::invalid_argument(
                "UDMA launch uses QPs outside the initialization reservation; reserve all plans before Buffer "
                "initialization");
        return {order, ranks_per_group_, p, workers_per_peer_, qps_per_worker_, uint32_t(visit), -1, 0};
    }
    // Validate before narrowing or any kernel submission. P/W/Q changes are
    // covered by the symmetric union reserved once in InitRuntime.
    if (!auto_resources_ || values.size() != 9 || values[0] != 1)
        throw std::invalid_argument("invalid or unreserved UDMA launch plan");
    const auto order = values[1], group = values[2], p = values[3], w = values[4], q = values[5];
    const auto v = values[6], copy = values[7], weight = values[8];
    // Dispatch plans also carry the normalized after-submit marker (2).
    // Spare-AIV copy (1) and weight transport overrides remain combine-only.
    if (order != kRankOrder || group != ranks_per_group_ || p < 1 || p > kMaxRankPeers || !ValidPeers(p) ||
        (w != 1 && w != 2) || (q != 1 && q != 2) || w * q > 2 || v < 4 || v > 128 || !ValidVisit(v) || copy < 0 ||
        copy > 2 || weight < 0 || weight > 2 || (!combine && ((copy != 0 && copy != 2) || weight)))
        throw std::invalid_argument("UDMA launch plan is outside the reserved schedule set");
    const auto owners = Workers(world_size_, p, order, group);
    const auto aivs = cores == 0 ? 32 : cores;
    if (cores < 0 || cores % 2 || owners * w > aivs || owners * w * q > kQpCount)
        throw std::invalid_argument("UDMA launch plan exceeds communication AIV/QP budget");
    if (!qp_reservation_.Allows(order, p, w, q))
        throw std::invalid_argument(
            "UDMA launch uses QPs outside the initialization reservation; reserve all plans before Buffer "
            "initialization");
    return {uint32_t(order), uint32_t(group), uint32_t(p), uint32_t(w),
            uint32_t(q),     uint32_t(v),     copy,        uint32_t(weight)};
}

ShmemInstance::~ShmemInstance()
{
    DestroyNoThrow();
}

void ShmemInstance::Init()
{
    if (initialized_) {
        return;
    }
    if (local_mem_size_ == 0) {
        throw std::runtime_error("ShmemInstance local_mem_size is not configured; call init(local_mem_size)");
    }

    if ((data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) != 0) {
#ifdef ACLSHMEM_SYNC_TIMEOUT_MAX_US
        constexpr uint32_t kMaxSyncTimeoutSeconds = ACLSHMEM_SYNC_TIMEOUT_MAX_US / kMicrosecondsPerSecond;
#else
        constexpr uint32_t kMaxSyncTimeoutSeconds = 3600U;
#endif
        const uint32_t seconds = ReadTimeoutSeconds("DEEPEP_NPU_TIMEOUT_SECONDS", 0, kMaxSyncTimeoutSeconds);
        // Zero is the SDK's inherit/default sentinel and is never a device-polling deadline.
        shmem_sync_timeout_us_ = static_cast<uint32_t>(seconds * kMicrosecondsPerSecond);
        npu_timeout_cycles_ = (seconds == 0 ? ascend_deepep::kDefaultNpuTimeoutSeconds : seconds) *
                              ascend_deepep::kNpuSystemCyclesPerSecond;
        notify_host_timeout_seconds_ = ReadTimeoutSeconds("DEEPEP_CPU_TIMEOUT_SECONDS", 120);
    }

    deepep::InstanceLock lock(deepep::instance_mutex());
    try {
        InitRuntime();
        deepep::select_instance(instance_id_);
        ffts_addr_ = shmemx_get_ffts_config();
        const int actual_rank = aclshmem_my_pe();
        const int actual_world_size = aclshmem_n_pes();
        if (actual_rank != rank_ || actual_world_size != world_size_) {
            throw std::runtime_error("CANN SHMEM PE information does not match the process group");
        }

        deepep_instance_barrier(instance_id_, ffts_addr_);
        initialized_ = true;
    } catch (...) {
        DestroyNoThrow();
        throw;
    }
}

void ShmemInstance::Init(int64_t local_mem_size)
{
    if (local_mem_size <= 0 || static_cast<uint64_t>(local_mem_size) > std::numeric_limits<uint64_t>::max()) {
        throw std::invalid_argument("local_mem_size must be greater than zero");
    }
    const auto requested_local_mem_size = static_cast<uint64_t>(local_mem_size);
    if ((requested_local_mem_size % kDeviceLargePageBytes) != 0) {
        throw std::invalid_argument("local_mem_size must be aligned to DEVICE_LARGE_PAGE_SIZE (2MB)");
    }
    if (local_mem_size_ != 0 && local_mem_size_ != requested_local_mem_size) {
        throw std::runtime_error("ShmemInstance local_mem_size has already been configured differently");
    }
    local_mem_size_ = requested_local_mem_size;
    Init();
}

void ShmemInstance::Init(int64_t local_mem_size, int64_t workspace_size)
{
    if (!use_1g_huge_pages_) {
        throw std::invalid_argument("workspace-backed initialization requires use_1g_huge_pages=True");
    }
    if (workspace_size <= 0) {
        throw std::invalid_argument("workspace_size must be greater than zero when using 1 GiB huge pages");
    }
    const auto requested_workspace_size = static_cast<uint64_t>(workspace_size);
    if (workspace_size_ != 0 && workspace_size_ != requested_workspace_size) {
        throw std::runtime_error("ShmemInstance workspace_size has already been configured differently");
    }
    workspace_size_ = requested_workspace_size;
    Init(local_mem_size);
}

void ShmemInstance::AllocateHugePageWorkspace()
{
    if (!use_1g_huge_pages_ || workspace_size_ == 0) {
        throw std::runtime_error("1 GiB huge-page workspace is not configured");
    }

    int32_t device_id = -1;
    ASCEND_DEEPEP_CHECK_ACL(aclrtGetDevice(&device_id));
    aclrtPhysicalMemProp property{};
    property.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    property.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    property.memAttr = ACL_HBM_MEM_HUGE1G;
    property.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    property.location.id = device_id;
    property.reserve = 0;

    size_t granularity = 0;
    ASCEND_DEEPEP_CHECK_ACL(
        aclrtMemGetAllocationGranularity(&property, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity));
    if (granularity != kDeviceHugePage1gBytes) {
        throw std::runtime_error("ACL_HBM_MEM_HUGE1G returned an unexpected allocation granularity: " +
                                 std::to_string(granularity));
    }
    if (workspace_size_ > std::numeric_limits<uint64_t>::max() - (granularity - 1)) {
        throw std::overflow_error("1 GiB huge-page workspace size overflows during alignment");
    }
    workspace_allocation_size_ = ((workspace_size_ + granularity - 1) / granularity) * granularity;

    try {
        ASCEND_DEEPEP_CHECK_ACL(
            aclrtMallocPhysical(&workspace_handle_, static_cast<size_t>(workspace_allocation_size_), &property, 0));
        ASCEND_DEEPEP_CHECK_ACL(aclrtReserveMemAddress(&workspace_source_ptr_,
                                                       static_cast<size_t>(workspace_allocation_size_), 0, nullptr, 0));
        ASCEND_DEEPEP_CHECK_ACL(aclrtMapMem(workspace_source_ptr_, static_cast<size_t>(workspace_allocation_size_), 0,
                                            workspace_handle_, 0));
        workspace_source_mapped_ = true;

        aclrtMemAccessDesc access{};
        access.flags = ACL_RT_MEM_ACCESS_FLAGS_READWRITE;
        access.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_id;
        ASCEND_DEEPEP_CHECK_ACL(
            aclrtMemSetAccess(workspace_source_ptr_, static_cast<size_t>(workspace_allocation_size_), &access, 1));
    } catch (...) {
        const auto original_error = std::current_exception();
        try {
            ReleaseHugePageWorkspace();
        } catch (...) {
        }
        std::rethrow_exception(original_error);
    }
}

void ShmemInstance::ReleaseHugePageWorkspace()
{
    if (workspace_source_mapped_) {
        ASCEND_DEEPEP_CHECK_ACL(aclrtUnmapMem(workspace_source_ptr_));
        workspace_source_mapped_ = false;
    }
    if (workspace_source_ptr_ != nullptr) {
        ASCEND_DEEPEP_CHECK_ACL(aclrtReleaseMemAddress(workspace_source_ptr_));
        workspace_source_ptr_ = nullptr;
    }
    if (workspace_handle_ != nullptr) {
        ASCEND_DEEPEP_CHECK_ACL(aclrtFreePhysical(workspace_handle_));
        workspace_handle_ = nullptr;
    }
    workspace_ptr_ = nullptr;
    workspace_allocation_size_ = 0;
}

std::vector<uint64_t> ShmemInstance::PeerQpMasks() const
{
    if (!qp_reservation_.Masks().empty()) return qp_reservation_.Masks();
    std::vector<uint64_t> masks(world_size_);
    for (int peer = 0; peer < world_size_; ++peer)
        masks[peer] = (tuning_session_ || auto_resources_)
                          ? ascend_deepep::udma::TuningPeerMask(rank_, peer, world_size_, ranks_per_group_)
                      : token_schedule_
                          ? ascend_deepep::udma::TokenPeerMask(rank_, peer)
                          : ascend_deepep::udma::PeerMask(
                                rank_, peer, world_size_, dispatch_peer_order_, combine_peer_order_, ranks_per_group_,
                                peers_per_group_per_worker_, workers_per_peer_ * qps_per_worker_);
    return masks;
}

void ShmemInstance::InitRuntime()
{
    if (acquired_global_runtime_) {
        throw std::runtime_error("previous SHMEM runtime cleanup is incomplete; destroy it before reinitializing");
    }

    deepep::InstanceLock lock(deepep::instance_mutex());
    ASCEND_DEEPEP_CHECK_ACL(aclrtGetCurrentContext(&device_context_));
    int32_t device = -1;
    ASCEND_DEEPEP_CHECK_ACL(aclrtGetDevice(&device));
    std::ostringstream config;
    config << "direct:" << device << ':' << rank_ << ':' << world_size_ << ':' << data_op_engine_type_ << ':'
           << shared_jetty_ << ':' << token_schedule_ << ':' << dispatch_peer_order_ << ':' << combine_peer_order_
           << ':' << ranks_per_group_ << ':' << peers_per_group_per_worker_ << ':' << workers_per_peer_ << ':'
           << qps_per_worker_ << ':' << tuning_session_ << ':' << auto_resources_ << ':' << bootstrap_key_
           << ":qp_plans=" << qp_plan_spec_;
    const bool first = !deepep_has_instances();
    TORCH_CHECK(!LocalAbortStarted(), "locally aborted instance cannot be reinitialized");
    instance_id_ = deepep_reserve_instance(config.str().c_str());
    sdk_released_ = false;
    bool runtime_started = false;
    try {
        const bool udma = (data_op_engine_type_ & ACLSHMEM_DATA_OP_UDMA) != 0;
        if (first && shared_jetty_) {
            if (world_size_ > static_cast<int>(ascend_deepep::udma::kQpCount * 8 + 1))
                throw std::invalid_argument("shared Jetty supports at most 257 ranks");
            // Refuse the SDK's independent-queue fallback on older HCOMM.
            void* hcomm = dlopen("libhcomm.so", RTLD_NOW | RTLD_LOCAL);
            if (!hcomm) throw std::runtime_error("shared Jetty requires libhcomm.so");
            const char* missing = nullptr;
            for (const char* symbol : {"HcommChannelConfigCreate", "HcommChannelConfigDestroy",
                                       "HcommChannelConfigSetInt", "HcommChannelCreateWithConfig"}) {
                if (!dlsym(hcomm, symbol)) missing = symbol;
            }
            dlclose(hcomm);
            if (missing) throw std::runtime_error(std::string("shared Jetty requires HCOMM symbol ") + missing);
        }
        aclshmemx_init_attr_t attributes{};
        FillInitAttributes(rank_, world_size_, local_mem_size_, ip_port_, data_op_engine_type_, &attributes);
        // Keep an aligned, rank-local copy alive throughout both initialization paths.
        aclshmemx_uniqueid_t uid{};
        auto init_flags = ACLSHMEMX_INIT_WITH_DEFAULT;
        if (!unique_id_.empty()) {
            auto* bytes = reinterpret_cast<unsigned char*>(&uid);
            std::copy(unique_id_.begin(), unique_id_.end(), bytes);
            ASCEND_DEEPEP_CHECK_SHMEM(aclshmemx_set_attr_uniqueid_args(
                rank_, world_size_, static_cast<int64_t>(local_mem_size_), &uid, &attributes));
            init_flags = ACLSHMEMX_INIT_WITH_UNIQUEID;
        }

        // Set after UID attribute setup, which may restore SDK defaults.
        attributes.option_attr.shm_init_timeout = shmem_init_timeout_secs_;
        attributes.option_attr.shm_create_timeout = shmem_init_timeout_secs_;
        attributes.option_attr.control_operation_timeout = shmem_init_timeout_secs_;
#ifdef shmemx_abort
        attributes.timeout_config.sync_timeout_us = shmem_sync_timeout_us_;
#elif defined(ACLSHMEM_SYNC_TIMEOUT_MAX_US)
        attributes.runtime_config.sync_timeout_us = shmem_sync_timeout_us_;
#endif
        const auto qp_count = shared_jetty_ ? ascend_deepep::udma::kQpCount : kUdmaQpCount;
#ifdef shmemx_abort
        // The SDK borrows both the table and its descriptor until init returns.
        std::vector<uint64_t> masks;
        aclshmem_udma_qp_config_t qp_config{};
        if (udma) {
            attributes.runtime_config.udma_qp_num = qp_count;
            if (shared_jetty_) {
                masks = PeerQpMasks();
                qp_config.peer_count = world_size_;
                qp_config.words_per_peer = 1;
                qp_config.qp_bitmap = masks.data();
                attributes.runtime_config.udma_qp_config = &qp_config;
            }
        }
#else
        if (first && udma) {
            ASCEND_DEEPEP_CHECK_SHMEM(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, qp_count));
#ifndef shmem_config_state_t
            ASCEND_DEEPEP_CHECK_SHMEM(aclshmemx_set_shared_jetty(ACLSHMEM_DATA_OP_UDMA, shared_jetty_));
#endif
            // The dev SDK configures shared Jetty in runtime_config, but still
            // copies peer masks through the process-wide setter before first init.
            // Older SDKs without this setter retain their dense channel layout.
            using SetPeerQpMasks = int (*)(const uint64_t*, uint32_t);
            auto set_masks = reinterpret_cast<SetPeerQpMasks>(dlsym(RTLD_DEFAULT, "aclshmemx_set_udma_peer_qp_masks"));
            if (set_masks) {
                const auto masks = shared_jetty_ ? PeerQpMasks() : std::vector<uint64_t>{};
                ASCEND_DEEPEP_CHECK_SHMEM(set_masks(masks.empty() ? nullptr : masks.data(), masks.size()));
            }
        }
#endif
#ifdef shmem_config_state_t
        if (udma) {
            attributes.runtime_config.udma_shared_jetty =
                shared_jetty_ ? ACLSHMEM_CONFIG_ENABLED : ACLSHMEM_CONFIG_DISABLED;
        }
#endif
        attributes.instance_id = instance_id_;
        deepep::InstanceEndpoint endpoint(attributes);
        {
            if (use_1g_huge_pages_) {
                AllocateHugePageWorkspace();
                aclshmemx_buffer_optional_attr_t optional_attributes{};
                optional_attributes.mem_handle = workspace_handle_;
                aclshmemx_buffer_desc_t descriptor{};
                descriptor.addr = workspace_source_ptr_;
                descriptor.size = workspace_allocation_size_;
                descriptor.optional_attr = &optional_attributes;
                // One descriptor keeps every existing kernel offset unchanged: workspace byte 0 is
                // symmetric-heap byte 0, and padding exists only beyond the public workspace capacity.
                ASCEND_DEEPEP_CHECK_SHMEM(aclshmemx_init_attr_with_buffers(init_flags, &attributes, &descriptor, 1));
                runtime_started = true;
                workspace_ptr_ = aclshmemx_get_buffer_ptr(workspace_source_ptr_);
                if (workspace_ptr_ == nullptr) {
                    throw std::runtime_error("CANN SHMEM failed to translate the 1 GiB huge-page workspace");
                }
            } else {
                ASCEND_DEEPEP_CHECK_SHMEM(aclshmemx_init_attr(init_flags, &attributes));
                runtime_started = true;
            }
        }
        bootstrap_keys.emplace(instance_id_, bootstrap_key_);
        acquired_global_runtime_ = true;
    } catch (...) {
        const auto original_error = std::current_exception();
        // The selected SDK rolls back a failed init itself. Never finalize a
        // different live instance. A failed finalize retains both its reservation
        // and backing memory, including through Init's outer DestroyNoThrow().
        if (runtime_started && aclshmemx_finalize(instance_id_) != 0) {
            acquired_global_runtime_ = true;
        } else {
            deepep_release_instance(instance_id_);
            try {
                ReleaseHugePageWorkspace();
            } catch (...) {
            }
        }
        std::rethrow_exception(original_error);
    }
}

void ShmemInstance::Barrier()
{
    if (!initialized_) {
        throw std::runtime_error("ShmemInstance is not initialized");
    }
    deepep_instance_barrier(instance_id_, ffts_addr_);
}

void ShmemInstance::WaitHandle(aclrtStream stream) const
{
    if (!initialized_) {
        throw std::runtime_error("ShmemInstance is not initialized");
    }
    deepep_instance_sync_do(stream, instance_id_, ffts_addr_, true);
}

void ShmemInstance::Synchronize(aclrtStream stream) const
{
    WaitHandle(stream);
    ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeStream(stream));
}

void ShmemInstance::Destroy()
{
    DestroyImpl(true);
}

void ShmemInstance::DestroyAfterBarrier()
{
    DestroyImpl(false);
}

void ShmemInstance::ReleaseNotifyHostCounts()
{
    if (!notify_host_counts_) return;
    if (notify_device_counts_) {
        ASCEND_DEEPEP_CHECK_ACL(aclrtHostUnregister(notify_host_counts_));
        notify_device_counts_ = nullptr;
    }
    ASCEND_DEEPEP_CHECK_ACL(aclrtFreeHost(notify_host_counts_));
    notify_host_counts_ = nullptr;
    notify_count_capacity_ = 0;
    notify_host_pending_ = false;
}

void ShmemInstance::AbortLocal()
{
    deepep::InstanceLock lock(deepep::instance_mutex());
    if (!acquired_global_runtime_) return;
    // The dev SDK exports aclshmemx_abort without the shmemx_abort alias.
    // Check support before changing the active instance or its lifecycle.
    auto abort_instance = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "aclshmemx_abort"));
    TORCH_CHECK(abort_instance != nullptr, "abort_local requires a SHMEM SDK with aclshmemx_abort");
    aclrtContext current = nullptr;
    ASCEND_DEEPEP_CHECK_ACL(aclrtGetCurrentContext(&current));
    TORCH_CHECK(current && current == device_context_, "abort_local requires the original Buffer device context");
    // An earlier attempt may have removed the context before returning an error.
    // Resolve the reserved ID again so a retry cannot abort the fallback instance.
    if (!sdk_released_) deepep::select_instance(instance_id_);
    local_abort_started_ = true;
    initialized_ = false;
    if (!sdk_released_) {
        ASCEND_DEEPEP_CHECK_SHMEM(abort_instance());
        sdk_released_ = true;
    }
    ReleaseNotifyHostCounts();
    ReleaseHugePageWorkspace();
    bootstrap_keys.erase(instance_id_);
    deepep_release_instance(instance_id_);
    acquired_global_runtime_ = false;
    ffts_addr_ = 0;
}

void ShmemInstance::DestroyImpl(bool synchronize)
{
    TORCH_CHECK(!LocalAbortStarted(), "cannot collectively destroy a locally aborted SHMEM instance");
    if (!initialized_ && !acquired_global_runtime_ && workspace_source_ptr_ == nullptr &&
        workspace_handle_ == nullptr) {
        return;
    }

    if (initialized_ && synchronize) {
        deepep_instance_barrier(instance_id_, ffts_addr_);
    }

    if (notify_host_counts_ != nullptr) {
        // A failed polling call may leave a writer running. Never unmap its target.
        ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeDevice());
        ReleaseNotifyHostCounts();
    }

    deepep::InstanceLock lock(deepep::instance_mutex());
    if (acquired_global_runtime_ && !sdk_released_) {
        ASCEND_DEEPEP_CHECK_SHMEM(aclshmemx_finalize(instance_id_));
        sdk_released_ = true;
    }
    initialized_ = false;
    ffts_addr_ = 0;
    ReleaseHugePageWorkspace();
    if (acquired_global_runtime_) {
        bootstrap_keys.erase(instance_id_);
        deepep_release_instance(instance_id_);
        acquired_global_runtime_ = false;
    }
}

void ShmemInstance::DestroyNoThrow() noexcept
{
    if (LocalAbortStarted()) return;
    try {
        DestroyImpl(false);
    } catch (...) {
    }
}

uint64_t ShmemInstance::FftsAddr() const
{
    return ffts_addr_;
}

bool ShmemInstance::Initialized() const
{
    return initialized_;
}

bool ShmemInstance::IsAvailable() const
{
    return initialized_;
}

int64_t ShmemInstance::Rank() const
{
    return rank_;
}

int64_t ShmemInstance::WorldSize() const
{
    return world_size_;
}

void* ShmemInstance::WorkspacePtr() const
{
    if (!initialized_ || !use_1g_huge_pages_ || workspace_ptr_ == nullptr) {
        throw std::runtime_error("1 GiB huge-page workspace is not available");
    }
    return workspace_ptr_;
}

bool ShmemInstance::Use1gHugePages() const
{
    return use_1g_huge_pages_;
}

void* ShmemInstance::PrepareNotifyHostCounts(std::size_t count)
{
    notify_host_wait_->Check();
    TORCH_CHECK(initialized_, "Notify host counts require an initialized Buffer");
    TORCH_CHECK(!notify_host_pending_, "previous Notify host-count publication did not complete");
    if (notify_host_unavailable_) return nullptr;
    TORCH_CHECK(count > 0 && count <= std::numeric_limits<std::size_t>::max() / sizeof(uint32_t),
                "invalid Notify host-count capacity");
    if (count > notify_count_capacity_) {
        if (notify_host_counts_ != nullptr) {
            ASCEND_DEEPEP_CHECK_ACL(aclrtHostUnregister(notify_host_counts_));
            ASCEND_DEEPEP_CHECK_ACL(aclrtFreeHost(notify_host_counts_));
            notify_host_counts_ = nullptr;
            notify_device_counts_ = nullptr;
            notify_count_capacity_ = 0;
        }
        ASCEND_DEEPEP_CHECK_ACL(aclrtMallocHost(&notify_host_counts_, count * sizeof(uint32_t)));
        const auto status = aclrtHostRegister(notify_host_counts_, count * sizeof(uint32_t), ACL_HOST_REGISTER_MAPPED,
                                              &notify_device_counts_);
        if (status != ACL_SUCCESS) {
            ASCEND_DEEPEP_CHECK_ACL(aclrtFreeHost(notify_host_counts_));
            notify_host_counts_ = nullptr;
            notify_device_counts_ = nullptr;
            notify_host_unavailable_ = true;
            TORCH_WARN("Notify host mapping unavailable (ACL status ", status, "); using count readback");
            return nullptr;
        }
        notify_count_capacity_ = count;
    }
    // Zero is not ready; count+1 makes an empty receive distinguishable from it.
    // The preceding wait consumed every sole-writer store before this reuse.
    auto* slots = static_cast<uint32_t*>(notify_host_counts_);
    for (std::size_t i = 0; i < count; ++i) __atomic_store_n(slots + i, 0U, __ATOMIC_RELEASE);
    notify_host_pending_ = true;
    return notify_device_counts_;
}

std::vector<int32_t> ShmemInstance::WaitNotifyHostCounts(std::size_t count, int64_t* total_observed_ns)
{
    auto* probe = ascend_deepep::trace::CurrentHostDispatchProbe();
    using ProbePoint = ascend_deepep::trace::DispatchProbePoint;
    using Stage = ascend_deepep::runtime::NotifyHostWait::Stage;
    TORCH_CHECK(notify_host_pending_ && count <= notify_count_capacity_, "Notify host counts were not prepared");
    const auto* slots = static_cast<const uint32_t*>(notify_host_counts_);
    const auto observe = [probe](Stage stage) {
        switch (stage) {
            case Stage::Pending:
                if (!probe->Has(ProbePoint::FirstPending)) probe->Mark(ProbePoint::FirstPending);
                break;
            case Stage::FirstReady:
                probe->Mark(ProbePoint::FirstCountReady);
                break;
            case Stage::AllReady:
                probe->Mark(ProbePoint::AllCountsReady);
                break;
        }
    };
    auto counts = probe ? notify_host_wait_->Wait(slots, count, notify_host_timeout_seconds_, rank_, instance_id_,
                                                  total_observed_ns, observe)
                        : notify_host_wait_->Wait(slots, count, notify_host_timeout_seconds_, rank_, instance_id_,
                                                  total_observed_ns);
    notify_host_pending_ = false;
    return counts;
}
