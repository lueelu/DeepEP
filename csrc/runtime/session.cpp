// Copyright (c) 2026, Lu Lu

#include "runtime/session.hpp"
#ifdef DEEPEP_LL_RDMA
#include "runtime/ll_core_config.hpp"
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/layout/ep/ep16_rdma_state.hpp>
#include "runtime/ll_rdma_qp_config.hpp"
#endif
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <exception>
#include <vector>
#include "kernels/udma_layout.hpp"
#include "runtime/udma_peer_masks.hpp"
#include <mutex>
#include <stdexcept>
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"
#include "host/data_plane/shmem_host_cc.h"
#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"
#include <limits>
#include <cstdio>

namespace deepep {
namespace {
std::mutex runtime_mutex;
bool occupied = false;
void check(int status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " failed (status=" + std::to_string(status) + ")");
    }
}

// The SDK's void Host barrier drops aclrtSynchronizeStream's error. Own the
// stream here so a failed initialization/close barrier cannot look successful.
bool init_trace_enabled()
{
    const char* value = std::getenv("DEEPEP_LL_INIT_TRACE");
    return value && std::strcmp(value, "1") == 0;
}
void init_trace(int rank, const char* stage)
{
    if (init_trace_enabled()) {
        std::fprintf(stderr, "[DeepEP init] rank=%d %s\n", rank, stage);
        std::fflush(stderr);
    }
}
void checked_barrier(int rank)
{
    init_trace(rank, "barrier enter");
    aclrtStream stream = nullptr;
    check(aclrtCreateStream(&stream), "create SHMEM barrier stream");
    aclshmemx_barrier_all_on_stream(stream);
    init_trace(rank, "barrier launched; synchronize enter");
    const int status = aclrtSynchronizeStream(stream);
    init_trace(rank, "barrier synchronize return");
    const int destroy_status = aclrtDestroyStream(stream);
    check(status, "SHMEM barrier completion");
    check(destroy_status, "destroy SHMEM barrier stream");
}

std::string check_peer_access(int rank, int world, uint64_t required_transports)
{
    const auto* state = static_cast<const aclshmem_device_host_state_t*>(dlsym(RTLD_DEFAULT, "g_state"));
    if (state == nullptr) return "Cannot verify peer access: SHMEM lacks the pinned SDK's g_state symbol";
    if (state->mype != rank || state->npes != world)
        return "Cannot verify peer access: SHMEM host state rank/world mismatch";
    std::string missing;
    std::string missing_udma;
    for (int peer = 0; peer < world; ++peer) {
        if (peer != rank && (required_transports & ACLSHMEM_TRANSPORT_MTE) &&
            (state->topo_list[peer] & ACLSHMEM_TRANSPORT_MTE) == 0) {
            if (!missing.empty()) missing += ",";
            missing += std::to_string(peer);
        }
        if (peer != rank && (required_transports & ACLSHMEM_TRANSPORT_UDMA) &&
            (state->topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA) == 0) {
            if (!missing_udma.empty()) missing_udma += ",";
            missing_udma += std::to_string(peer);
        }
    }
    if (!missing.empty())
        return "Runtime rank=" + std::to_string(rank) + " has peers without MTE mappings: " + missing +
               "; all peers must share an MTE-accessible UB domain for completion signals";
    if (!missing_udma.empty())
        return "Runtime rank=" + std::to_string(rank) + " has peers without UDMA transport: " + missing_udma;
    return {};
}

SessionOptions legacy_options(bool udma, bool megamoe, bool mpi, bool combine_only, bool use_1g_huge_pages)
{
    if (megamoe && udma)
        throw std::invalid_argument("MegaMoE UDMA resources must be selected through its backend factory");
    return SessionOptions{megamoe, udma, false, megamoe ? (1ULL << 30) : ((1ULL << 63) - 1U), 0, mpi,
                          combine_only, use_1g_huge_pages};
}
}  // namespace

bool Session::busy()
{
    std::lock_guard<std::mutex> guard(runtime_mutex);
    return occupied || aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED;
}

Session::Session(int rank, int size, uint64_t bytes, const std::string& endpoint, unsigned timeout, bool udma,
                 bool megamoe, bool mpi, bool combine_only, bool use_1g_huge_pages)
: Session(rank, size, bytes, endpoint, timeout,
          legacy_options(udma, megamoe, mpi, combine_only, use_1g_huge_pages))
{}

Session::Session(int rank, int size, uint64_t bytes, const std::string& endpoint, unsigned timeout,
                 const SessionOptions& options)
{
    init_trace(rank, "Session constructor enter");
    const char* backend_env = std::getenv("DEEPEP_LL_BACKEND");
    const std::string backend = backend_env ? backend_env : "mte";
    if (backend != "mte" && backend != "rdma") throw std::invalid_argument("DEEPEP_LL_BACKEND must be mte or rdma");
    ll_rdma_ = backend == "rdma";
    const bool udma = options.udma;
    const bool megamoe = options.megamoe;
    megamoe_roce_ = options.roce_qps != 0;
    if (megamoe_roce_ && (!megamoe || udma || size != 32))
        throw std::invalid_argument("Hierarchical MegaMoE requires EP32 and the MTE/RoCE engines");
    const bool mpi = options.mpi;
    const bool combine_only = options.combine_only;
    const bool use_1g_huge_pages = options.use_1g_huge_pages;
    if (ll_rdma_ && (udma || megamoe || combine_only || use_1g_huge_pages))
        throw std::invalid_argument("RDMA LL requires a plain LL Session; mixed HT/UDMA runtimes are unsupported");
#ifndef DEEPEP_LL_RDMA
    if (ll_rdma_) throw std::runtime_error("RDMA selected but wheel lacks DEEPEP_LL_RDMA=ON; no MTE fallback");
#endif
    if (combine_only && (!udma || megamoe)) throw std::invalid_argument("Combine-only requires UDMA");
    if (use_1g_huge_pages && (!udma || megamoe))
        throw std::invalid_argument("1 GiB huge pages require the Elastic UDMA runtime");
    use_1g_huge_pages_ = use_1g_huge_pages;
    const char* dense_env = std::getenv("DEEPEP_SHMEM_DENSE_QPS");
    const std::string dense = dense_env == nullptr ? "0" : dense_env;
    if (dense != "0" && dense != "1") throw std::invalid_argument("DEEPEP_SHMEM_DENSE_QPS must be 0 or 1");
    combine_only_ = combine_only;
    constexpr uint64_t alignment = 2ULL * 1024 * 1024;
    if (size < 2 || size > (megamoe ? 128 : 512) || (!megamoe && (size & (size - 1))) || rank < 0 || rank >= size ||
        bytes < alignment || bytes > options.maximum_bytes || bytes % alignment != 0 || timeout < 1 || timeout > 3600 ||
        (megamoe && (mpi || combine_only || use_1g_huge_pages)) ||
        (!mpi && (endpoint.empty() || endpoint.size() >= ACLSHMEM_MAX_IP_PORT_LEN ||
                  endpoint.find('\0') != std::string::npos))) {
        throw std::invalid_argument("Invalid rank, capacity, timeout or bootstrap endpoint");
    }
    // BF16 and FP8 use the same peer-table transport at every supported EP size.
    peer_table_ = udma && !megamoe;
    if (peer_table_ && (size < 2 || size > 512 || (size & (size - 1)))) {
        throw std::invalid_argument("peer-table requires EP2/4/8/16/32/64/128/256/512");
    }
    std::lock_guard<std::mutex> guard(runtime_mutex);
    if (occupied || aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
        throw std::runtime_error("A SHMEM runtime already exists in this process");
    }
    check(aclrtGetCurrentContext(&context_), "aclrtGetCurrentContext");
    if (context_ == nullptr) {
        throw std::runtime_error("Initialize the framework NPU context before creating a runtime");
    }
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::string(soc).rfind("Ascend950", 0) != 0) {
        throw std::runtime_error("This runtime build is qualified only for Ascend950");
    }
    aclshmemx_init_attr_t attr{};
    aclshmemx_uniqueid_t uid{};
    attr.my_pe = rank;
    attr.n_pes = size;
    const uint64_t workspace_bytes = bytes + ((bytes == (8ULL << 30)) ? (2ULL << 20) : 0ULL);
    uint64_t staging_bytes = 0;
#ifdef DEEPEP_LL_RDMA
    const bool cross_host_roce = ll_rdma_ && size > int(deep_ep::kNumRanksPerHost);
    const bool ep16_ll = ll_rdma_ && size == int(deep_ep::kNumRanksPerHost);
    bool ep16_roce = false;
    deep_ep::ep16_rdma::ControlHeader ep16_rdma_control{};
    if (ll_rdma_) {
        if (bytes != (8ULL << 30)) throw std::invalid_argument("RDMA LL requires the 8 GiB workspace");
        low_latency_cores_ = query_ll_core_config().active;
    }
    if (ep16_ll) {
        uint32_t percent = deep_ep::ep16_rdma::kDefaultOffloadPercent;
        if (const char* env_pct = std::getenv("DEEPEP_EP16_RDMA_OFFLOAD")) {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(env_pct, &end, 10);
            if (!*env_pct || *end || parsed > 100UL)
                throw std::invalid_argument("DEEPEP_EP16_RDMA_OFFLOAD must be an integer in [0, 100]");
            percent = uint32_t(parsed);
        }
        ep16_rdma_control.offload_percent = percent;
        if (percent > 0U) {
            const char* gid = std::getenv("DEEPEP_UBX_RDMA_GID_INDEX");
            char* end = nullptr;
            const unsigned long value = gid ? std::strtoul(gid, &end, 10) : 128UL;
            if (!gid || !*gid || *end || value > 127UL)
                throw std::invalid_argument(
                    "EP16 RDMA offload requires DEEPEP_UBX_RDMA_GID_INDEX in [0,127] "
                    "(or set DEEPEP_EP16_RDMA_OFFLOAD=0 for URMA+MEM only)");
            ep16_rdma_control.gid_index = uint32_t(value);
            ep16_rdma_control.max_send_sge = 4U;
            ep16_rdma_control.enabled = 1U;
            ep16_roce = true;
            ll_rdma_qps_ = deep_ep::ep16_rdma::kRoceQpsPerPeer;
            validate_ll_rdma_qps(ll_rdma_qps_, true);
            staging_bytes = (deep_ep::ep16_rdma::kTotalBytes + alignment - 1U) / alignment * alignment;
        }
    } else if (cross_host_roce) {
        ll_rdma_qps_ = low_latency_cores_;
        validate_ll_rdma_qps(ll_rdma_qps_, true);
        const uint64_t used_staging = uint64_t(ll_rdma_qps_) * deep_ep::rdma::kCoreBytes;
        staging_bytes = (used_staging + alignment - 1U) / alignment * alignment;
    }
#endif
    const uint64_t allocation_bytes = workspace_bytes + staging_bytes;
    attr.local_mem_size = allocation_bytes;
    if (!mpi) {
        std::memcpy(attr.ip_port, endpoint.c_str(), endpoint.size() + 1);
    }
    // A null communicator selects MPI_COMM_WORLD. The SHMEM MPI plugin owns
    // MPI_Init/Finalize when the application has not initialized MPI itself.
    attr.comm_args = mpi ? nullptr : &uid;
    const bool ep16_pair8_urma = !udma && !megamoe && size == 16 && bytes == (8ULL << 30);
    attr.option_attr.data_op_engine_type =
        (udma || ep16_pair8_urma) ? static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA)
                                  : ACLSHMEM_DATA_OP_MTE;
#ifdef DEEPEP_LL_RDMA
    if (ep16_roce) {
        attr.option_attr.data_op_engine_type = static_cast<data_op_engine_type_t>(
            ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_ROCE);
    } else if (cross_host_roce) {
        attr.option_attr.data_op_engine_type =
            static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_ROCE);
    }
#endif
    if (megamoe_roce_) attr.option_attr.data_op_engine_type =
        static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_ROCE);
    attr.option_attr.shm_init_timeout = timeout;
    attr.option_attr.shm_create_timeout = timeout;
    attr.option_attr.control_operation_timeout = timeout;
    using SetPeerQpMasks = int (*)(const uint64_t*, uint32_t);
    auto set_masks = (udma || ep16_pair8_urma)
                         ? reinterpret_cast<SetPeerQpMasks>(dlsym(RTLD_DEFAULT, "aclshmemx_set_udma_peer_qp_masks"))
                         : nullptr;
    // Preserve option_attr.version from attr{}: the SDK uses it to recognize
    // the appended runtime_config layout.
    if (udma || ep16_pair8_urma) attr.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_ENABLED;
    // A failed initialization can leave SDK state behind. Keep the process
    // reserved until a new process is launched; do not finalize foreign state.
    occupied = true;
    bool init_attempted = false;
    bool runtime_started = false;
    try {
#ifdef DEEPEP_LL_RDMA
        if (cross_host_roce || ep16_roce)
            check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, ll_rdma_qps_), "ROCE QP configuration");
#endif
        if (ep16_pair8_urma) {
            // EP16 TileXR URMA+RDMA+MEM Dispatch + Pair8 Combine UDMA budget:
            // 3 same-4P Mesh peers x 4 QPs (0..3) = 12 Mesh Jetties, plus
            // 16 shared CLOS Jetties (qp 0..15 across cross-4P peers) = 28 Jetties < 32/UDIE.
            // Dispatch uses 4 groups x 4 CLOS Jetties (with dedicated slot-7 rank^8 Jetty 4*g+3);
            // Pair8 Combine reuses qp 0 (same-4P) and qp 0..5 (cross-4P) serially on the same stream.
            check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 16U), "aclshmemx_set_qp_num(EP16 URMA)");
            if (set_masks) {
                std::vector<uint64_t> masks(size, 0ULL);
                for (int peer = 0; peer < size; ++peer) {
                    masks[peer] = (peer == rank) ? 0ULL : (((rank >> 2) == (peer >> 2)) ? 0xFULL : 0xFFFFULL);
                }
                check(set_masks(masks.data(), masks.size()), "aclshmemx_set_udma_peer_qp_masks(EP16 URMA)");
                sparse_qp_enabled_ = true;
            }
        }
        if (megamoe_roce_) check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, options.roce_qps), "MegaMoE RoCE QPs");
        if (options.dedicated_peer_qp) {
            // MegaMoE owns one UDMA QP per peer and does not use shared Clos
            // SQs.  This branch is selected only by the MegaMoE factory.
            check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, 1U), "aclshmemx_set_qp_num(MegaMoE)");
            attr.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;
            if (set_masks) check(set_masks(nullptr, 0U), "aclshmemx_set_udma_peer_qp_masks(clear, MegaMoE)");
        } else if (udma) {
            // Combine owns pairs 0..15; peer-table Dispatch uses pairs 0..7.
            // Serialized operators reuse the bank, not concurrent SQ writers.
            // The pinned SDK shares Clos SQs across peers; MESH routes are separate.
            check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, ascend_deepep::udma_layout::kQpCount),
                  "aclshmemx_set_qp_num");
            std::vector<uint64_t> masks;
            if (set_masks && dense != "1") {
                masks.resize(size);
                for (int peer = 0; peer < size; ++peer)
                    masks[peer] = combine_only ? first_hit_schedule::CombineQpMask(rank, peer, size)
                                               : udma_admission::PeerMask(rank, peer, size);
            }
            if (set_masks) {
                check(set_masks(masks.empty() ? nullptr : masks.data(), masks.size()),
                      "aclshmemx_set_udma_peer_qp_masks");
                sparse_qp_enabled_ = !masks.empty();
            }
        }
        const auto mode = mpi ? ACLSHMEMX_INIT_WITH_MPI : ACLSHMEMX_INIT_WITH_DEFAULT;
        if (use_1g_huge_pages_) {
            allocate_huge_workspace(allocation_bytes);
            aclshmemx_buffer_optional_attr_t optional{};
            optional.mem_handle = huge_page_handle_;
            aclshmemx_buffer_desc_t descriptor{};
            descriptor.addr = huge_page_source_;
            descriptor.size = huge_page_bytes_;
            descriptor.optional_attr = &optional;
            // The fixed prefix is the entire workspace; only SDK metadata uses the allocator.
            attr.local_mem_size = 0;
            init_attempted = true;
            check(aclshmemx_init_attr_with_buffers(mode, &attr, &descriptor, 1), "aclshmemx_init_attr_with_buffers");
            runtime_started = true;
            workspace_ = aclshmemx_get_buffer_ptr(huge_page_source_);
            if (reinterpret_cast<uintptr_t>(workspace_) % 512U != 0)
                throw std::runtime_error("SHMEM returned an unaligned 1 GiB workspace");
        } else {
            init_attempted = true;
            init_trace(rank, "SHMEM init enter");
            check(aclshmemx_init_attr(mode, &attr), "aclshmemx_init_attr");
            init_trace(rank, "SHMEM init return");
            runtime_started = true;
            // Peer-table aggregate packets require physical 512B boundaries.
            init_trace(rank, "workspace allocation enter");
            workspace_ = (udma || ll_rdma_ || megamoe_roce_ || ep16_pair8_urma) ? aclshmem_align(512U, allocation_bytes)
                                                                               : aclshmem_malloc(allocation_bytes);
            init_trace(rank, "workspace allocation return");
        }
        if (workspace_ == nullptr) {
            throw std::runtime_error("SHMEM workspace allocation or translation failed");
        }
        if ((ll_rdma_ || megamoe_roce_) && reinterpret_cast<uintptr_t>(workspace_) % 512U)
            throw std::runtime_error("RDMA workspace requires 512-byte alignment");
        init_trace(rank, "workspace memset enter");
        check(aclrtMemset(workspace_, allocation_bytes, 0, allocation_bytes), "aclrtMemset");
        init_trace(rank, "workspace memset return");
        if (staging_bytes) {
            ll_rdma_stage_ = static_cast<uint8_t*>(workspace_) + workspace_bytes;
#ifdef DEEPEP_LL_RDMA
            if (ep16_roce) {
                auto* control = static_cast<uint8_t*>(ll_rdma_stage_) + deep_ep::ep16_rdma::kControlOffset;
                check(aclrtMemcpy(control, sizeof(ep16_rdma_control), &ep16_rdma_control,
                                  sizeof(ep16_rdma_control), ACL_MEMCPY_HOST_TO_DEVICE),
                      "initialize EP16 RDMA control header");
            }
#endif
        }
        if (options.required_peer_transports) {
            peer_access_error_ = check_peer_access(rank, size, options.required_peer_transports);
        }
        bytes_ = bytes;
        allocation_bytes_ = allocation_bytes;
        rank_ = rank;
        world_ = size;
        udma_ = udma;
        closed_ = false;
    } catch (...) {
        const auto original_error = std::current_exception();
        if (runtime_started && !use_1g_huge_pages_ && workspace_ != nullptr) {
            aclshmem_free(workspace_);
            workspace_ = nullptr;
        }
        if (!init_attempted || (runtime_started && aclshmem_finalize() == 0)) {
            try {
                release_huge_workspace();
                occupied = false;
            } catch (...) {
                // Retain the process reservation if a caller-owned mapping cannot be released.
            }
        }
        std::rethrow_exception(original_error);
    }
}

void Session::allocate_huge_workspace(uint64_t bytes)
{
    constexpr uint64_t page_bytes = 1ULL << 30;
    if (bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - (page_bytes - 1))
        throw std::overflow_error("1 GiB workspace size overflows during alignment");
    int32_t device = -1;
    check(aclrtGetDevice(&device), "aclrtGetDevice");
    aclrtPhysicalMemProp property{};
    property.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    property.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    property.memAttr = ACL_HBM_MEM_HUGE1G;
    property.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    property.location.id = device;
    size_t granularity = 0;
    check(aclrtMemGetAllocationGranularity(&property, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity),
          "aclrtMemGetAllocationGranularity(ACL_HBM_MEM_HUGE1G)");
    if (granularity != page_bytes) throw std::runtime_error("ACL_HBM_MEM_HUGE1G requires 1 GiB allocation granularity");
    huge_page_bytes_ = ((bytes + page_bytes - 1) / page_bytes) * page_bytes;
    check(aclrtMallocPhysical(&huge_page_handle_, huge_page_bytes_, &property, 0), "aclrtMallocPhysical(HUGE1G)");
    check(aclrtReserveMemAddress(&huge_page_source_, huge_page_bytes_, 0, nullptr, 0), "aclrtReserveMemAddress");
    check(aclrtMapMem(huge_page_source_, huge_page_bytes_, 0, huge_page_handle_, 0), "aclrtMapMem");
    huge_page_mapped_ = true;
    aclrtMemAccessDesc access{};
    access.flags = ACL_RT_MEM_ACCESS_FLAGS_READWRITE;
    access.location = property.location;
    check(aclrtMemSetAccess(huge_page_source_, huge_page_bytes_, &access, 1), "aclrtMemSetAccess");
}

void Session::release_huge_workspace()
{
    if (huge_page_mapped_) {
        check(aclrtUnmapMem(huge_page_source_), "aclrtUnmapMem");
        huge_page_mapped_ = false;
    }
    if (huge_page_source_ != nullptr) {
        check(aclrtReleaseMemAddress(huge_page_source_), "aclrtReleaseMemAddress");
        huge_page_source_ = nullptr;
    }
    if (huge_page_handle_ != nullptr) {
        check(aclrtFreePhysical(huge_page_handle_), "aclrtFreePhysical");
        huge_page_handle_ = nullptr;
    }
    huge_page_bytes_ = 0;
}

#ifdef DEEPEP_BUILD_EP_GMM_FUSED
size_t Session::udma_unique_id_size()
{
    return sizeof(aclshmemx_uniqueid_t);
}

std::vector<uint8_t> Session::udma_unique_id()
{
    std::lock_guard<std::mutex> guard(runtime_mutex);
    aclshmemx_uniqueid_t uid{};
    check(aclshmemx_get_uniqueid(&uid), "aclshmemx_get_uniqueid");
    std::vector<uint8_t> bytes(sizeof(uid));
    std::memcpy(bytes.data(), &uid, sizeof(uid));
    return bytes;
}

std::unique_ptr<Session> Session::create_udma(int rank, int size, uint64_t heap_bytes, uint64_t workspace_bytes,
                                              const std::string& endpoint, const std::vector<uint8_t>& uid_bytes)
{
    if (size < 1 || size > 8 || rank < 0 || rank >= size ||
        heap_bytes > uint64_t(std::numeric_limits<int64_t>::max()) || workspace_bytes == 0 ||
        workspace_bytes > heap_bytes || (!uid_bytes.empty() && uid_bytes.size() != sizeof(aclshmemx_uniqueid_t)) ||
        (uid_bytes.empty() && (endpoint.empty() || endpoint.size() >= ACLSHMEM_MAX_IP_PORT_LEN ||
                               endpoint.find('\0') != std::string::npos))) {
        throw std::invalid_argument("Invalid UDMA rank, heap, workspace, bootstrap endpoint or unique ID");
    }
    std::lock_guard<std::mutex> guard(runtime_mutex);
    if (occupied || aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
        throw std::runtime_error("A SHMEM runtime already exists in this process");
    }
    std::unique_ptr<Session> session(new Session());
    check(aclrtGetCurrentContext(&session->context_), "aclrtGetCurrentContext");
    if (session->context_ == nullptr) {
        throw std::runtime_error("Initialize the framework NPU context before creating a runtime");
    }
    const char* soc = aclrtGetSocName();
    if (soc == nullptr || std::string(soc).rfind("Ascend950", 0) != 0) {
        throw std::runtime_error("This runtime build is qualified only for Ascend950");
    }
    aclshmemx_init_attr_t attr{};
    aclshmemx_uniqueid_t uid{};
    auto mode = ACLSHMEMX_INIT_WITH_DEFAULT;
    if (uid_bytes.empty()) {
        attr.my_pe = rank;
        attr.n_pes = size;
        attr.local_mem_size = heap_bytes;
        std::memcpy(attr.ip_port, endpoint.c_str(), endpoint.size() + 1);
        uid.version = ACLSHMEM_UNIQUEID_VERSION;
        uid.my_pe = rank;
        uid.n_pes = size;
        attr.comm_args = &uid;
    } else {
        std::memcpy(&uid, uid_bytes.data(), sizeof(uid));
        check(aclshmemx_set_attr_uniqueid_args(rank, size, static_cast<int64_t>(heap_bytes), &uid, &attr),
              "aclshmemx_set_attr_uniqueid_args");
        mode = ACLSHMEMX_INIT_WITH_UNIQUEID;
    }
    // Preserve the locked SDK's optional-attribute version and timeout defaults.
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_UDMA;
    occupied = true;
    check(aclshmemx_init_attr(mode, &attr), "aclshmemx_init_attr");
    try {
        session->workspace_ = aclshmem_malloc(workspace_bytes);
        if (session->workspace_ == nullptr) {
            throw std::runtime_error("aclshmem_malloc failed");
        }
        check(aclrtMemset(session->workspace_, workspace_bytes, 0, workspace_bytes), "aclrtMemset");
        session->bytes_ = workspace_bytes;
        session->allocation_bytes_ = workspace_bytes;
        session->rank_ = rank;
        session->world_ = size;
        session->udma_ = true;
        session->closed_ = false;
    } catch (...) {
        if (session->workspace_ != nullptr) {
            aclshmem_free(session->workspace_);
            session->workspace_ = nullptr;
        }
        if (aclshmem_finalize() == 0) {
            occupied = false;
        }
        throw;
    }
    return session;
}

uintptr_t Session::udma_workspace_address() const
{
    std::lock_guard<std::mutex> guard(runtime_mutex);
    check_context();
    if (!udma_) {
        throw std::runtime_error("This runtime does not own a UDMA workspace");
    }
    return reinterpret_cast<uintptr_t>(workspace_);
}
#endif

void Session::check_context() const
{
    if (poisoned_) {
        throw std::runtime_error("Runtime cleanup failed; restart the distributed job");
    }
    if (closed_) {
        throw std::runtime_error("Runtime is closed");
    }
    aclrtContext current = nullptr;
    check(aclrtGetCurrentContext(&current), "aclrtGetCurrentContext");
    if (current != context_) {
        throw std::runtime_error("Use the runtime on its creating NPU context");
    }
}

uintptr_t Session::workspace_address() const
{
    check_context();
    return reinterpret_cast<uintptr_t>(workspace_);
}

void Session::barrier(bool host_coordinated)
{
    std::lock_guard<std::mutex> guard(runtime_mutex);
    check_context();
    if (ll_rdma_ || megamoe_roce_) {
        if (!host_coordinated) throw std::runtime_error("NDR barrier requires HCCL Host coordination");
        return;
    }
    try { checked_barrier(rank_); }
    catch (...) { poisoned_ = true; throw; }
}

void Session::close(bool host_coordinated)
{
    std::lock_guard<std::mutex> guard(runtime_mutex);
    if (closed_) {
        return;
    }
    check_context();
    if ((ll_rdma_ || megamoe_roce_) && !host_coordinated)
        throw std::runtime_error("NDR close requires HCCL Host coordination");
    try { if (!ll_rdma_ && !megamoe_roce_) checked_barrier(rank_); }
    catch (...) { poisoned_ = true; throw; }
    if (workspace_ != nullptr && !use_1g_huge_pages_) {
        aclshmem_free(workspace_);
        workspace_ = nullptr;
    }
    // On failure retain the reservation and never claim successful cleanup.
    const int status = aclshmem_finalize();
    if (status != 0) {
        poisoned_ = true;
        check(status, "aclshmem_finalize (restart the distributed job)");
    }
    workspace_ = nullptr;
    try {
        release_huge_workspace();
    } catch (...) {
        poisoned_ = true;
        throw;
    }
    occupied = false;
    closed_ = true;
}
}  // namespace deepep
