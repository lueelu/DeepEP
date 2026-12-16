// Copyright (c) 2026, Lu Lu

#include "runtime/session.hpp"
#include "runtime/instances.hpp"
#include "runtime/instance_endpoint.hpp"
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <dlfcn.h>
#include <vector>
#include "kernels/udma_layout.hpp"
#include "kernels/common.hpp"
#include "runtime/udma_peer_masks.hpp"
#include <mutex>
#include <stdexcept>
#include "host/init/shmem_host_init.h"
#include "host/mem/shmem_host_heap.h"
#include "host/data_plane/shmem_host_cc.h"
#include "host/data_plane/shmem_host_p2p_sync.h"
#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"
#include <limits>

namespace deepep {
namespace {

// HT groups consecutive EP ranks, regardless of host boundaries.
constexpr int kRanksPerMesh = 8;

void check(int status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " failed (status=" + std::to_string(status) + ")");
    }
}

std::string check_peer_access(int rank, int world, uint64_t required_transports)
{
    // MegaMoE checks both transports. The SDK exposes the per-peer topology only in its internal host state.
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

// HT Dispatch uses QP0 for both direct sends and forwarding within a logical Mesh.
// Check that SHMEM assigned a Clos route to QP0 for each cross-host peer in that Mesh.
std::string check_clos_qps(uint32_t rank, uint32_t lanes)
{
    if (!lanes) return {};
    using GetLayer = decltype(&aclshmemx_get_qp_net_layer);
    const auto get_layer = reinterpret_cast<GetLayer>(dlsym(RTLD_DEFAULT, "aclshmemx_get_qp_net_layer"));
    if (!get_layer) return "Cannot verify cross-host Clos routes: SHMEM lacks aclshmemx_get_qp_net_layer";
    for (uint32_t lane = 0; lane < kRanksPerMesh; ++lane) {
        if (!(lanes & (1U << lane))) continue;
        const uint32_t peer = rank / kRanksPerMesh * kRanksPerMesh + lane;
        aclshmemx_net_layer_t layer = ACLSHMEM_NET_LAYER_DEFAULT;
        const int status = get_layer(ACLSHMEM_DATA_OP_UDMA, peer, 0U, &layer);
        if (status != 0 || layer != ACLSHMEM_NET_LAYER_1) {
            return "Expected a Clos route from rank " + std::to_string(rank) + " to peer " + std::to_string(peer) +
                   " on QP0 (status=" + std::to_string(status) + ", layer=" + std::to_string(layer) + ")";
        }
    }
    return {};
}

SessionOptions make_legacy_options(bool udma, bool megamoe, bool mpi, bool combine_only, bool use_1g_huge_pages,
                                   bool megamoe_train)
{
    if (megamoe && udma)
        throw std::invalid_argument("MegaMoE UDMA resources must be selected through its backend factory");
    SessionOptions options;
    options.megamoe = megamoe;
    options.megamoe_train = megamoe_train;
    options.udma = udma;
    options.dedicated_peer_qp = false;
    options.maximum_bytes = megamoe ? static_cast<uint64_t>(Session::kMegaMoeCapacityLimit) : ((1ULL << 63) - 1U);
    options.required_peer_transports = 0;
    options.mpi = mpi;
    options.combine_only = combine_only;
    options.use_1g_huge_pages = use_1g_huge_pages;
    return options;
}
}  // namespace

bool Session::busy()
{
    InstanceLock guard(instance_mutex());
    return !deepep_has_instances() && aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED;
}

Session::Session(int rank, int size, uint64_t bytes, const std::string& endpoint, unsigned timeout, bool udma,
                 bool megamoe, bool mpi, bool combine_only, bool use_1g_huge_pages,
                 const std::vector<uint8_t>& uid_bytes, bool megamoe_train, const std::vector<uint32_t>& host_ids)
    : Session(rank, size, bytes, endpoint, timeout,
              make_legacy_options(udma, megamoe, mpi, combine_only, use_1g_huge_pages, megamoe_train), uid_bytes,
              host_ids)
{
}

Session::Session(int rank, int size, uint64_t bytes, const std::string& endpoint, unsigned timeout,
                 const SessionOptions& options, const std::vector<uint8_t>& uid_bytes,
                 const std::vector<uint32_t>& host_ids)
{
    const bool udma = options.udma;
    const bool megamoe = options.megamoe;
    const bool megamoe_train = options.megamoe_train;
    const bool mpi = options.mpi;
    const bool combine_only = options.combine_only;
    const bool use_1g_huge_pages = options.use_1g_huge_pages;
    if (megamoe_train && (udma || megamoe || mpi || combine_only || use_1g_huge_pages))
        throw std::invalid_argument("Training requires a dedicated MTE Session");
    if (combine_only && (!udma || megamoe)) throw std::invalid_argument("Combine-only requires UDMA");
    if (use_1g_huge_pages && (!udma || megamoe))
        throw std::invalid_argument("1 GiB huge pages require the Elastic UDMA runtime");
    if (options.dedicated_peer_qp && (!megamoe || !udma || combine_only))
        throw std::invalid_argument("Dedicated peer QPs require MegaMoE UDMA");
    use_1g_huge_pages_ = use_1g_huge_pages;
    const char* dense_env = std::getenv("DEEPEP_SHMEM_DENSE_QPS");
    const std::string dense = dense_env == nullptr ? "0" : dense_env;
    if (dense != "0" && dense != "1") throw std::invalid_argument("DEEPEP_SHMEM_DENSE_QPS must be 0 or 1");
    combine_only_ = combine_only;
    constexpr uint64_t alignment = 2ULL * 1024 * 1024;
    if (size < 2 || size > (megamoe ? 128 : (megamoe_train ? 1024 : 512)) ||
        (!megamoe && !megamoe_train && (size & (size - 1))) || rank < 0 || rank >= size || bytes < alignment ||
        bytes > options.maximum_bytes || bytes % alignment != 0 || timeout < 1 || timeout > 3600 || (megamoe && mpi) ||
        (!mpi && uid_bytes.empty() &&
         (endpoint.empty() || endpoint.size() >= ACLSHMEM_MAX_IP_PORT_LEN ||
          endpoint.find('\0') != std::string::npos))) {
        throw std::invalid_argument("Invalid rank, capacity, timeout or bootstrap endpoint");
    }
    // BF16 and FP8 use the same peer-table transport at every supported EP size.
    peer_table_ = udma && !megamoe;
    if (peer_table_ && (size < 2 || size > 512 || (size & (size - 1)))) {
        throw std::invalid_argument("peer-table requires EP2/4/8/16/32/64/128/256/512");
    }
    bool cross_host = false;
    bool split_mesh = false;
    if (!host_ids.empty()) {
        if (!peer_table_ || host_ids.size() != static_cast<size_t>(size))
            throw std::invalid_argument("host_ids requires one ID per Mesh+Clos UDMA rank");
        const int local_mesh = rank / kRanksPerMesh;
        for (int peer = 0; peer < size; ++peer) {
            const int mesh = peer / kRanksPerMesh;
            if (host_ids[peer] != host_ids[mesh * kRanksPerMesh]) split_mesh = true;
            if (host_ids[peer] == host_ids[rank]) continue;
            cross_host = true;
            if (mesh == local_mesh) cross_host_lanes_ |= 1U << (peer % kRanksPerMesh);
        }
        // LL kernels use MTE. If LL is available, defer the QP0 check until the first HT Dispatch.
        const bool can_use_ll = !combine_only && bytes == (8ULL << 30) && size >= 16 && size <= 256;
        ht_route_check_pending_ = split_mesh && can_use_ll;
    }
    // In a split Mesh, different cores can post to QP0 for different Clos peers.
    // Disable sharing on every rank to keep those writers on separate send queues.
    shared_jetty_ = udma && !options.dedicated_peer_qp && !split_mesh;
    InstanceLock guard(instance_mutex());
    if ((megamoe || megamoe_train || mpi) && deepep_has_instances())
        throw std::runtime_error("MPI bootstrap and MegaMoE require exclusive runtime ownership");
    if (!uid_bytes.empty() && uid_bytes.size() != sizeof(aclshmemx_uniqueid_t))
        throw std::invalid_argument("Invalid SHMEM UID size");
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
    const uint64_t allocation_bytes = bytes + ((bytes == (8ULL << 30)) ? (2ULL << 20) : 0ULL);
    attr.local_mem_size = allocation_bytes;
    if (!mpi) {
        std::memcpy(attr.ip_port, endpoint.c_str(), endpoint.size() + 1);
    }
    // A null communicator selects MPI_COMM_WORLD. The SHMEM MPI plugin owns
    // MPI_Init/Finalize when the application has not initialized MPI itself.
    attr.comm_args = mpi ? nullptr : &uid;
    attr.option_attr.data_op_engine_type =
        udma ? static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA) : ACLSHMEM_DATA_OP_MTE;
    attr.option_attr.shm_init_timeout = timeout;
    attr.option_attr.shm_create_timeout = timeout;
    attr.option_attr.control_operation_timeout = timeout;
    if (udma) {
        attr.runtime_config.udma_shared_jetty = shared_jetty_ ? ACLSHMEM_CONFIG_ENABLED : ACLSHMEM_CONFIG_DISABLED;
    }
    int32_t device = -1;
    check(aclrtGetDevice(&device), "aclrtGetDevice");
    std::ostringstream config;
    config << "mesh_clos:" << device << ':' << rank << ':' << size << ':' << udma << ':' << combine_only << ':' << dense
           << ':' << megamoe << ':' << mpi << ':' << megamoe_train << ':' << options.dedicated_peer_qp;
    if (!shared_jetty_)
        for (uint32_t host : host_ids) config << ':' << host;
    const bool first = !deepep_has_instances();
    instance_id_ = deepep_reserve_instance(config.str().c_str());
    attr.instance_id = instance_id_;
    bool runtime_started = false;
    try {
        sparse_qp_enabled_ = udma && !options.dedicated_peer_qp && dense != "1";
        if (udma && first) {
            // MegaMoE dedicated mode uses one independent QP per remote peer.
            const uint32_t qp_count = options.dedicated_peer_qp ? 1U : ascend_deepep::udma_layout::kQpCount;
            check(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, qp_count), "aclshmemx_set_qp_num");
            std::vector<uint64_t> masks;
            if (sparse_qp_enabled_) {
                masks.resize(size);
                for (int peer = 0; peer < size; ++peer)
                    masks[peer] = combine_only ? first_hit_schedule::CombineQpMask(rank, peer, size)
                                               : udma_admission::PeerMask(rank, peer, size);
            }
            check(aclshmemx_set_udma_peer_qp_masks(masks.empty() ? nullptr : masks.data(), masks.size()),
                  "aclshmemx_set_udma_peer_qp_masks");
        }
        auto mode = mpi ? ACLSHMEMX_INIT_WITH_MPI : ACLSHMEMX_INIT_WITH_DEFAULT;
        if (!uid_bytes.empty()) {
            std::memcpy(&uid, uid_bytes.data(), sizeof(uid));
            attr.ip_port[0] = '\0';
            mode = ACLSHMEMX_INIT_WITH_UNIQUEID;
        }
        InstanceEndpoint endpoint_config(attr);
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
            check(aclshmemx_init_attr_with_buffers(mode, &attr, &descriptor, 1), "aclshmemx_init_attr_with_buffers");
            runtime_started = true;
            workspace_ = aclshmemx_get_buffer_ptr(huge_page_source_);
            if (reinterpret_cast<uintptr_t>(workspace_) % 512U != 0)
                throw std::runtime_error("SHMEM returned an unaligned 1 GiB workspace");
        } else {
            check(aclshmemx_init_attr(mode, &attr), "aclshmemx_init_attr");
            runtime_started = true;
            // Peer-table aggregate packets require physical 512B boundaries.
            workspace_ = udma ? aclshmem_align(512U, allocation_bytes) : aclshmem_malloc(allocation_bytes);
        }
        if (workspace_ == nullptr) {
            throw std::runtime_error("SHMEM workspace allocation or translation failed");
        }
        check(aclrtMemset(workspace_, allocation_bytes, 0, allocation_bytes), "aclrtMemset");
        if (options.required_peer_transports) {
            peer_access_error_ = check_peer_access(rank, size, options.required_peer_transports);
        }
        if (cross_host && peer_access_error_.empty()) {
            // Completion signals need MTE access to every peer, including peers in other logical Mesh groups.
            if (aclshmemx_instance_ctx_set(instance_id_) != 0)
                peer_access_error_ = "Cannot select SHMEM instance for peer access";
            else
                peer_access_error_ = check_peer_access(rank, size, ACLSHMEM_TRANSPORT_MTE);
            if (!ht_route_check_pending_ && peer_access_error_.empty())
                peer_access_error_ = check_clos_qps(rank, cross_host_lanes_);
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
        if (!runtime_started || aclshmemx_finalize(instance_id_) == 0) {
            try {
                release_huge_workspace();
                deepep_release_instance(instance_id_);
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
    InstanceLock guard(instance_mutex());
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
    InstanceLock guard(instance_mutex());
    if (deepep_has_instances() || aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED) {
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
    session->instance_id_ = deepep_reserve_instance("ep_gmm_fused");
    bool runtime_started = false;
    try {
        check(aclshmemx_init_attr(mode, &attr), "aclshmemx_init_attr");
        runtime_started = true;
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
        if (!runtime_started || aclshmemx_finalize(session->instance_id_) == 0) {
            deepep_release_instance(session->instance_id_);
        }
        throw;
    }
    return session;
}

uintptr_t Session::udma_workspace_address() const
{
    InstanceLock guard(instance_mutex());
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

void Session::check_ht_routes() const
{
    InstanceLock guard(instance_mutex());
    check_context();
    select_instance(instance_id_);
    const auto error = check_clos_qps(rank_, cross_host_lanes_);
    if (!error.empty()) throw std::runtime_error(error);
}

void Session::barrier()
{
    InstanceLock guard(instance_mutex());
    check_context();
    select_instance(instance_id_);
    deepep_instance_barrier(instance_id_, shmemx_get_ffts_config());
}

void Session::close()
{
    release_resources(true);
}

void Session::abort_initialization()
{
    // Skip the device barrier on initialization failure. All ranks still finalize SHMEM.
    release_resources(false);
}

void Session::release_resources(bool synchronize)
{
    InstanceLock guard(instance_mutex());
    if (closed_) {
        return;
    }
    check_context();
    select_instance(instance_id_);
    if (synchronize) deepep_instance_barrier(instance_id_, shmemx_get_ffts_config());
    if (workspace_ != nullptr && !use_1g_huge_pages_) {
        aclshmem_free(workspace_);
        workspace_ = nullptr;
    }
    // On failure retain the reservation and never claim successful cleanup.
    const int status = aclshmemx_finalize(instance_id_);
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
    deepep_release_instance(instance_id_);
    closed_ = true;
}
}  // namespace deepep
