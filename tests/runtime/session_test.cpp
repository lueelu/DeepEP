// Copyright (c) 2026, Lu Lu

// Link-time SDK doubles test ownership decisions, never ABI/device support.
#include "runtime/session.hpp"
#include "runtime/instances.hpp"
#include "runtime/megamoe_session.hpp"
#include "runtime/udma_peer_masks.hpp"
#include <array>
#include <memory>
#include "host/init/shmem_host_init.h"
#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

// Export the same host state that the MegaMoE transport check reads from SHMEM.
aclshmem_device_host_state_t g_state{};

namespace {
std::vector<std::pair<int, uint32_t>> route_queries;
int initialized = 0, allocations = 0, frees = 0, finalized = 0, barriers = 0, memsets = 0;
int init_status = 0, memset_status = 0, finalize_status = 0;
bool allocation_failure = false;
int qp_count = 0;
int mask_calls = 0;
std::vector<uint64_t> peer_masks;
aclshmem_config_state_t shared_jetty = ACLSHMEM_CONFIG_DEFAULT;
int expected_world = 2;
uint64_t expected_bytes = 2 << 20;
int storage[128]{}, context_token = 0, another_context = 0;
uint32_t current_id = 0;
std::array<int, 128> states{};
void* current_context = &context_token;
void* source_address = reinterpret_cast<void*>(0x100000000ULL);
void* symmetric_address = reinterpret_cast<void*>(0x200000000ULL);
int physical_token = 0;
uint64_t physical_bytes = 0;
size_t page_granularity = 1ULL << 30;
std::string fault;
std::vector<std::string> physical_calls;
bool huge_registered = false;
template <class Action>
void fails(Action action)
{
    bool failed = false;
    try {
        action();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}
}  // namespace
int aclrtGetCurrentContext(aclrtContext* context)
{
    *context = current_context;
    return 0;
}
const char* aclrtGetSocName()
{
    return "Ascend950";
}
int aclrtMemset(void* destination, size_t maximum, int value, size_t count)
{
    assert(destination == (huge_registered ? symmetric_address : &storage[current_id]));
    assert(maximum == expected_bytes && count == expected_bytes && value == 0);
    ++memsets;
    return memset_status;
}
int aclrtGetDevice(int32_t* device)
{
    *device = 3;
    return 0;
}
int aclrtMemGetAllocationGranularity(const aclrtPhysicalMemProp* p, int mode, size_t* result)
{
    assert(p->handleType == ACL_MEM_HANDLE_TYPE_NONE && p->allocationType == ACL_MEM_ALLOCATION_TYPE_PINNED);
    assert(p->memAttr == ACL_HBM_MEM_HUGE1G && p->location.id == 3 && p->location.type == ACL_MEM_LOCATION_TYPE_DEVICE);
    assert(p->reserve == 0 && mode == ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM);
    *result = page_granularity;
    return fault == "granularity" ? -1 : 0;
}
int aclrtMallocPhysical(aclrtDrvMemHandle* handle, size_t bytes, const aclrtPhysicalMemProp* p, uint64_t flags)
{
    assert(p->memAttr == ACL_HBM_MEM_HUGE1G && flags == 0);
    assert(bytes == (((expected_bytes + (1ULL << 30) - 1) >> 30) << 30));
    physical_calls.push_back("allocate");
    if (fault == "allocate") return -1;
    *handle = &physical_token;
    physical_bytes = bytes;
    return 0;
}
int aclrtReserveMemAddress(void** addr, size_t bytes, size_t alignment, void* requested, uint64_t flags)
{
    assert(bytes == physical_bytes && alignment == 0 && requested == nullptr && flags == 0);
    physical_calls.push_back("reserve");
    if (fault == "reserve") return -1;
    *addr = source_address;
    return 0;
}
int aclrtMapMem(void* addr, size_t bytes, size_t offset, aclrtDrvMemHandle handle, uint64_t flags)
{
    assert(addr == source_address && bytes == physical_bytes && offset == 0 && handle == &physical_token && flags == 0);
    physical_calls.push_back("map");
    return fault == "map" ? -1 : 0;
}
int aclrtMemSetAccess(void* addr, size_t bytes, const aclrtMemAccessDesc* access, size_t count)
{
    assert(addr == source_address && bytes == physical_bytes && count == 1);
    assert(access->flags == ACL_RT_MEM_ACCESS_FLAGS_READWRITE && access->location.id == 3);
    assert(access->location.type == ACL_MEM_LOCATION_TYPE_DEVICE);
    physical_calls.push_back("access");
    return fault == "access" ? -1 : 0;
}
int aclrtUnmapMem(void* addr)
{
    assert(addr == source_address && initialized == 0);
    physical_calls.push_back("unmap");
    return fault == "unmap" ? -1 : 0;
}
int aclrtReleaseMemAddress(void* addr)
{
    assert(addr == source_address && initialized == 0);
    physical_calls.push_back("release-address");
    return fault == "release-address" ? -1 : 0;
}
int aclrtFreePhysical(aclrtDrvMemHandle handle)
{
    assert(handle == &physical_token && initialized == 0);
    physical_calls.push_back("free-physical");
    return fault == "free-physical" ? -1 : 0;
}
int aclshmemx_init_attr_with_buffers(int mode, aclshmemx_init_attr_t* attr, const aclshmemx_buffer_desc_t* descriptors,
                                     size_t count)
{
    assert(attr->runtime_config.udma_shared_jetty == ACLSHMEM_CONFIG_ENABLED);
    assert(mode == ACLSHMEMX_INIT_WITH_DEFAULT || mode == ACLSHMEMX_INIT_WITH_MPI);
    aclshmemx_instance_ctx_set(attr->instance_id);
    assert(attr->n_pes == expected_world && attr->local_mem_size == 0 && count == 1);
    assert(attr->option_attr.data_op_engine_type == (ACLSHMEM_DATA_OP_MTE | ACLSHMEM_DATA_OP_UDMA));
    assert(descriptors->addr == source_address && descriptors->size == physical_bytes);
    assert(descriptors->optional_attr->mem_handle == &physical_token);
    assert(descriptors->optional_attr->fabric_handle == nullptr);
    for (auto value : descriptors->reserved) assert(value == 0);
    for (auto value : descriptors->optional_attr->reserved) assert(value == 0);
    physical_calls.push_back("register");
    if (init_status == 0) initialized = 2;
    huge_registered = true;
    return init_status;
}
void* aclshmemx_get_buffer_ptr(const void* addr)
{
    assert(addr == source_address && initialized == 2);
    physical_calls.push_back("translate");
    return fault == "translate"   ? nullptr
           : fault == "unaligned" ? static_cast<char*>(symmetric_address) + 16
                                  : symmetric_address;
}
int aclshmemx_init_status()
{
    return initialized;
}
int aclshmemx_init_attr(int, aclshmemx_init_attr_t* attr)
{
    aclshmemx_instance_ctx_set(attr->instance_id);
    shared_jetty = attr->runtime_config.udma_shared_jetty;
    if (!qp_count) {
        assert(shared_jetty == ACLSHMEM_CONFIG_DEFAULT && mask_calls == 0);
    } else {
        g_state.mype = attr->my_pe;
        g_state.npes = attr->n_pes;
        for (int peer = 0; peer < attr->n_pes; ++peer)
            g_state.topo_list[peer] = ACLSHMEM_TRANSPORT_MTE | ACLSHMEM_TRANSPORT_UDMA;
        if (fault == "no-mapping") g_state.topo_list[1] = ACLSHMEM_TRANSPORT_UDMA;
        if (fault == "no-remote-mapping") g_state.topo_list[8] = ACLSHMEM_TRANSPORT_UDMA;
        if (fault == "no-udma") g_state.topo_list[1] = ACLSHMEM_TRANSPORT_MTE;
    }
    assert(attr->n_pes == expected_world && attr->local_mem_size == expected_bytes);
    assert(attr->option_attr.data_op_engine_type == (ACLSHMEM_DATA_OP_MTE | (qp_count ? ACLSHMEM_DATA_OP_UDMA : 0)));
    if (init_status == 0) {
        initialized = 2;
    }
    return init_status;
}
extern "C" int aclshmemx_get_qp_net_layer(data_op_engine_type_t engine, int peer, uint32_t qp,
                                          aclshmemx_net_layer_t* layer)
{
    assert(engine == ACLSHMEM_DATA_OP_UDMA && initialized == 2 && shared_jetty == ACLSHMEM_CONFIG_DISABLED);
    assert(qp == 0 && (peer_masks.empty() || peer_masks.at(peer) == 1U));
    route_queries.emplace_back(peer, qp);
    if (fault == "query") return -3;
    if (fault == "unset") return 0;
    *layer = fault == "mesh" ? ACLSHMEM_NET_LAYER_0 : ACLSHMEM_NET_LAYER_1;
    return 0;
}
int aclshmemx_set_qp_num(data_op_engine_type_t engine, uint32_t count)
{
    assert(engine == ACLSHMEM_DATA_OP_UDMA && (count == 1 || count == 32) && initialized == 0);
    qp_count = count;
    return 0;
}
int aclshmemx_set_udma_peer_qp_masks(const uint64_t* masks, uint32_t count)
{
    assert(initialized == 0 && qp_count > 0);
    assert((masks == nullptr) == (count == 0));
    ++mask_calls;
    peer_masks.clear();
    if (masks) peer_masks.assign(masks, masks + count);
    return fault == "masks" ? -1 : 0;
}
int aclshmem_finalize()
{
    if (huge_registered) physical_calls.push_back("finalize");
    ++finalized;
    if (finalize_status == 0) {
        initialized = 0;
    }
    return finalize_status;
}
void* aclshmem_malloc(size_t bytes)
{
    assert(bytes == expected_bytes);
    ++allocations;
    return allocation_failure ? nullptr : &storage[current_id];
}
// Match the aligned allocation API used by Session; reuse the existing fault-injection stub.
void* aclshmem_align(size_t, size_t bytes)
{
    return aclshmem_malloc(bytes);
}
void aclshmem_free(void* value)
{
    assert(value == &storage[current_id]);
    ++frees;
}
void aclshmem_barrier_all()
{
    ++barriers;
}

int aclshmemx_instance_ctx_set(uint64_t id)
{
    assert(id < states.size());
    states[current_id] = initialized;
    current_id = static_cast<uint32_t>(id);
    initialized = states[current_id];
    return 0;
}
int aclshmemx_finalize(uint64_t id)
{
    aclshmemx_instance_ctx_set(id);
    const auto rc = aclshmem_finalize();
    if (id != 0 && rc == 0) aclshmemx_instance_ctx_set(0);
    return rc;
}
uint64_t shmemx_get_ffts_config()
{
    return 0;
}
int aclrtCreateStream(aclrtStream* stream)
{
    *stream = &storage[0];
    return 0;
}
int aclrtSynchronizeStream(aclrtStream)
{
    return 0;
}
int aclrtDestroyStream(aclrtStream)
{
    return 0;
}
extern "C" void deepep_instance_sync_do(void*, uint32_t id, uint64_t, bool)
{
    assert((id == current_id ? initialized : states[id]) == 2);
    ++barriers;
}

void check_admission_rollback(deepep::Session& session)
{
    const int barriers_before = barriers, frees_before = frees, finalized_before = finalized;
    session.abort_initialization();
    session.close();
    assert(session.closed() && barriers == barriers_before);
    assert(frees == frees_before + 1 && finalized == finalized_before + 1);
}

void test_split_mesh(bool missing_symbol)
{
    const char* addr = "tcp://127.0.0.1:19091";
    auto open = [&](int rank, const std::vector<uint32_t>& hosts, bool combine_only = false) {
        route_queries.clear();
        return deepep::Session(rank, expected_world, expected_bytes, addr, 30, true, false, false, combine_only, false,
                               {}, false, hosts);
    };
    if (missing_symbol) {
        auto split = open(0, {0, 1});
        assert(!split.shared_jetty() && shared_jetty == ACLSHMEM_CONFIG_DISABLED && !split.sparse_qp_enabled());
        assert(split.peer_access_error().find("g_state") != std::string::npos);
        check_admission_rollback(split);
        auto local = open(0, {});
        assert(local.shared_jetty() && shared_jetty == ACLSHMEM_CONFIG_ENABLED && local.peer_access_error().empty());
        local.close();
        return;
    }
    // A second dense instance must also query the QP0 route to peer 1.
    auto dense = open(0, {0, 1});
    auto second = open(0, {0, 1});
    assert(!dense.sparse_qp_enabled() && dense.peer_access_error().empty());
    assert(second.instance_id() != dense.instance_id() && current_id == second.instance_id());
    assert(second.peer_access_error().empty() && route_queries.size() == 1 && route_queries[0].first == 1);
    second.close();
    dense.close();
    unsetenv("DEEPEP_SHMEM_DENSE_QPS");
    fails([&] { open(0, {0}); });
    fails([&] {
        deepep::Session s(0, 2, expected_bytes, addr, 30, false, false, false, false, false, {}, false, {0, 1});
    });
    assert(!deepep_has_instances() && allocations == frees);
    // A split anywhere in the EP group requires private queues on all ranks.
    for (const std::vector<uint32_t>& hosts :
         std::vector<std::vector<uint32_t>>{{0, 1},
                                            {0, 1, 2, 0},
                                            {0, 0, 0, 0, 1, 1, 1, 1},
                                            {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
                                            {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 1, 2, 2, 2, 2}}) {
        expected_world = static_cast<int>(hosts.size());
        for (int rank = 0; rank < expected_world; ++rank) {
            for (bool combine_only : {false, true}) {
                auto s = open(rank, hosts, combine_only);
                assert(!s.shared_jetty() && shared_jetty == ACLSHMEM_CONFIG_DISABLED && s.sparse_qp_enabled() &&
                       qp_count == 32);
                assert(s.peer_access_error().empty() && peer_masks.size() == hosts.size());
                uint32_t lanes = 0;
                std::vector<std::pair<int, uint32_t>> expected;
                for (int peer = 0; peer < expected_world; ++peer) {
                    const auto mask = combine_only ? first_hit_schedule::CombineQpMask(rank, peer, expected_world)
                                                   : deepep::udma_admission::PeerMask(rank, peer, expected_world);
                    if (rank / 8 == peer / 8 && hosts[rank] != hosts[peer]) {
                        // The sparse mask reserves only QP0 for a cross-host peer in the same logical Mesh.
                        assert(mask == 1U);
                        lanes |= 1U << (peer % 8);
                        expected.emplace_back(peer, 0);
                    }
                    assert(peer_masks[peer] == mask);
                }
                assert(!s.ht_route_check_pending() && s.cross_host_lanes() == lanes && route_queries == expected);
                s.close();
            }
        }
    }
    const std::vector<uint32_t> hosts{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    auto aligned = open(0, hosts);
    assert(aligned.shared_jetty() && shared_jetty == ACLSHMEM_CONFIG_ENABLED && route_queries.empty() &&
           !aligned.cross_host_lanes());
    assert(aligned.peer_access_error().empty());
    const int before_close = barriers;
    aligned.close();
    assert(barriers == before_close + 1);
    fault = "no-remote-mapping";
    auto missing = open(0, hosts);
    assert(missing.shared_jetty() && route_queries.empty());
    assert(missing.peer_access_error().find("without MTE mappings: 8") != std::string::npos);
    check_admission_rollback(missing);
    fault.clear();
    // Rank zero sees the same local peers, but the other logical group's placement changed.
    auto first = open(0, {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2});
    fails([&] { open(0, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2}); });
    first.close();
    expected_world = 2;
    fault = "no-mapping";
    auto unmapped = open(0, {0, 1});
    assert(unmapped.peer_access_error().find("without MTE mappings: 1") != std::string::npos);
    assert(route_queries.empty());
    check_admission_rollback(unmapped);
    for (const auto* error : {"query", "unset", "mesh"}) {
        fault = error;
        auto s = open(0, {0, 1});
        assert(s.peer_access_error().find("peer 1 on QP0") != std::string::npos);
        check_admission_rollback(s);
    }
    assert(!deepep_has_instances());
}

void test_split_ll()
{
    const uint64_t capacity = 8ULL << 30;
    expected_bytes = capacity + (2ULL << 20);
    auto open = [&](const std::vector<uint32_t>& hosts, bool combine_only = false) {
        route_queries.clear();
        expected_world = static_cast<int>(hosts.size());
        return deepep::Session(0, expected_world, capacity, "tcp://127.0.0.1:19091", 30, true, false, false,
                               combine_only, false, {}, false, hosts);
    };
    std::vector<uint32_t> hosts{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    auto aligned = open(hosts);
    assert(!aligned.ht_route_check_pending() && aligned.shared_jetty() && route_queries.empty());
    assert(aligned.peer_access_error().empty());
    // Simulate another rank reporting an error after local checks passed.
    check_admission_rollback(aligned);
    hosts.assign(16, 0);
    hosts[15] = 1;
    auto other = open(hosts);
    assert(other.ht_route_check_pending() && !other.cross_host_lanes() && !other.shared_jetty());
    other.check_ht_routes();
    assert(route_queries.empty());
    other.close();

    hosts[1] = 1;
    fault = "mesh";
    auto both = open(hosts);
    assert(both.ht_route_check_pending() && both.peer_access_error().empty() && route_queries.empty());
    fails([&] { both.check_ht_routes(); });
    assert(route_queries.size() == 1 && route_queries[0].first == 1);
    fault.clear();
    both.check_ht_routes();
    both.close();
    auto ht = open(hosts, true);
    assert(!ht.ht_route_check_pending() && route_queries.size() == 1);
    ht.close();

    fault = "no-mapping";
    auto unmapped = open(hosts);
    assert(unmapped.peer_access_error().find("without MTE mappings: 1") != std::string::npos);
    check_admission_rollback(unmapped);
    fault.clear();
    hosts.assign(256, 0);
    hosts.back() = 1;
    auto largest = open(hosts);
    assert(largest.ht_route_check_pending() && !largest.shared_jetty());
    largest.close();
    hosts.assign(512, 0);
    hosts.back() = 1;
    auto ht_only = open(hosts);
    assert(!ht_only.ht_route_check_pending() && !ht_only.shared_jetty());
    ht_only.close();
}

int main(int argc, char** argv)
{
    assert(argc == 2);
    setenv("DEEPEP_SHMEM_DENSE_QPS", "1", 1);
    const std::string mode = argv[1];
    if (mode == "split-ll") {
        test_split_ll();
        return 0;
    }
    if (mode == "split-mesh" || mode == "split-no-query") {
        test_split_mesh(mode == "split-no-query");
        return 0;
    }
    auto create = []() { return deepep::Session(0, 2, 2 << 20, "tcp://127.0.0.1:19091", 30); };
    if (mode.rfind("multi-", 0) == 0 || mode == "instance-limit") {
        auto a = create();
        void* original = a.workspace();
        assert(a.instance_id() == 0);
        assert(deepep_is_only_instance(0) && !deepep_is_only_instance(1));
        if (mode == "multi-config") {
            fails([&]() { deepep::Session b(0, 4, expected_bytes, "tcp://127.0.0.1:19100", 30); });
            assert(deepep_next_instance() == 1 && a.workspace() == original && finalized == 0);
        } else if (mode == "multi-init-fault") {
            init_status = -1;
            fails(create);
            init_status = 0;
            assert(deepep_next_instance() == 1 && a.workspace() == original && finalized == 0);
            a.barrier();
        } else if (mode == "instance-limit") {
            std::vector<std::unique_ptr<deepep::Session>> sessions;
            for (uint32_t id = 1; id < 128; ++id) {
                sessions.emplace_back(new deepep::Session(0, 2, expected_bytes, "tcp://127.0.0.1:19100", 30));
                assert(sessions.back()->instance_id() == id);
            }
            fails(create);
            for (auto& session : sessions) session->close();
        } else {
            expected_bytes = 4 << 20;
            deepep::Session b(0, 2, expected_bytes, "tcp://127.0.0.1:19100", 30);
            assert(b.instance_id() == 1 && b.workspace() != original && a.workspace() == original);
            assert(!deepep_is_only_instance(0) && !deepep_is_only_instance(1));
            a.barrier();
            b.barrier();
            a.close();
            assert(!b.closed());
            assert(!deepep_is_only_instance(0) && deepep_is_only_instance(1));
            b.barrier();
            expected_bytes = 2 << 20;
            auto c = create();
            assert(c.instance_id() == 0 && c.workspace() != b.workspace());
            c.close();
            b.close();
            assert(!deepep_has_instances() && frees == 3 && finalized == 3);
            assert(!deepep_is_only_instance(1));
            return 0;
        }
        a.close();
        assert(!deepep_has_instances());
    } else if (mode.rfind("huge-", 0) == 0) {
        fault = mode.substr(5);
        if (fault == "rounded") expected_bytes = (1ULL << 30) + (2 << 20);
        if (fault == "exact") expected_bytes = 4ULL << 30;
        if (fault == "ll-guard") expected_bytes = (8ULL << 30) + (2ULL << 20);
        if (fault == "overflow") expected_bytes = (1ULL << 63) - (2 << 20);
        if (fault == "wrong-granularity") page_granularity = 2 << 20;
        if (fault == "init") init_status = -1;
        if (fault == "memset") memset_status = -1;
        if (fault == "finalize") finalize_status = -1;
        const uint64_t logical_bytes = fault == "ll-guard" ? 8ULL << 30 : expected_bytes;
        auto create_huge = [&]() {
            return deepep::Session(0, 2, logical_bytes, "tcp://127.0.0.1:19091", 30, true, false, fault == "mpi", true,
                                   true);
        };
        const std::vector<std::string> setup{"allocate", "reserve", "map", "access", "register", "translate"};
        if (fault == "normal" || fault == "rounded" || fault == "exact" || fault == "ll-guard" || fault == "mpi" ||
            fault == "abandoned" || fault == "finalize" || fault == "unmap" || fault == "release-address" ||
            fault == "free-physical") {
            auto session = create_huge();
            assert(session.use_1g_huge_pages() && session.workspace() == symmetric_address);
            assert(session.workspace_allocation_bytes() == physical_bytes && session.capacity() == logical_bytes);
            assert(allocations == 0 && frees == 0 && physical_calls == setup && memsets == 1);
            if (fault == "abandoned") return 0;
            if (fault == "finalize" || fault == "unmap" || fault == "release-address" || fault == "free-physical") {
                fails([&]() { session.close(); });
                const auto calls = physical_calls;
                fails([&]() { session.close(); });
                fails([&]() { session.barrier(); });
                assert(deepep_has_instances() && !session.closed() && calls == physical_calls);
                assert(physical_calls.back() == fault && finalized == 1 && frees == 0);
                return 0;
            }
            session.close();
            session.close();
            auto expected = setup;
            expected.insert(expected.end(), {"finalize", "unmap", "release-address", "free-physical"});
            assert(physical_calls == expected && frees == 0 && finalized == 1 && !deepep::Session::busy());
        } else {
            fails(create_huge);
            assert(frees == 0 && allocations == 0 && !deepep::Session::busy());
            std::vector<std::string> expected;
            if (fault == "allocate") expected = {"allocate"};
            if (fault == "reserve") expected = {"allocate", "reserve", "free-physical"};
            if (fault == "map") expected = {"allocate", "reserve", "map", "release-address", "free-physical"};
            if (fault == "access")
                expected = {"allocate", "reserve", "map", "access", "unmap", "release-address", "free-physical"};
            if (fault == "init")
                expected = {"allocate", "reserve",         "map",          "access", "register",
                            "unmap",    "release-address", "free-physical"};
            if (fault == "translate" || fault == "unaligned" || fault == "memset") {
                expected = setup;
                expected.insert(expected.end(), {"finalize", "unmap", "release-address", "free-physical"});
            }
            assert(physical_calls == expected);
        }
    } else if (mode == "low-latency" || mode.rfind("ll-rank-bias-", 0) == 0) {
        expected_world = mode == "low-latency" ? 16 : std::stoi(mode.substr(13));
        const uint64_t logical_bytes = 8ULL << 30;
        expected_bytes = logical_bytes + (2ULL << 20);
        // Exercise the highest rank, full guard allocation, original-pointer
        // ownership and logical capacity independently of the EP size.
        deepep::Session session(expected_world - 1, expected_world, logical_bytes, "tcp://xxx.xxx.xxx.xxx:xxxxx", 30,
                                true);
        assert(session.capacity() == logical_bytes && session.workspace() == &storage[current_id] && memsets == 1);
        assert(session.workspace_allocation_bytes() == expected_bytes);
        assert(uint64_t(expected_world - 1) * 1024U < expected_bytes - logical_bytes);
        session.close();
        assert(frees == 1 && finalized == 1 && !deepep::Session::busy());
    } else if (mode == "ep16-small-workspace") {
        expected_world = 16;
        deepep::Session session(0, 16, expected_bytes, "tcp://xxx.xxx.xxx.xxx:xxxxx", 30, true);
        assert(session.capacity() == (2 << 20));
        session.close();
        assert(frees == 1 && finalized == 1 && !deepep::Session::busy());
    } else if (mode == "udma") {
        deepep::Session session(0, 2, 2 << 20, "tcp://127.0.0.1:19091", 30, true);
        assert(session.udma() && session.shared_jetty() && qp_count == 32);
        assert(shared_jetty == ACLSHMEM_CONFIG_ENABLED && mask_calls == 1 && peer_masks.empty());
        session.close();
        assert(!deepep::Session::busy());
    } else if (mode == "qp-masks") {
        for (int world : {128, 256, 512}) {
            expected_world = world;
            for (bool dense : {false, true}) {
                for (bool combine : {true, false}) {
                    setenv("DEEPEP_SHMEM_DENSE_QPS", dense ? "1" : "0", 1);
                    const auto previous = mask_calls;
                    auto make = [&]() {
                        return deepep::Session(0, world, expected_bytes, "tcp://127.0.0.1:19091", 30, true, false,
                                               false, combine);
                    };
                    auto a = make();
                    auto b = make();
                    assert(a.combine_only() == combine && b.combine_only() == combine);
                    assert(a.sparse_qp_enabled() == !dense && b.sparse_qp_enabled() == !dense);
                    assert(qp_count == 32 && shared_jetty == ACLSHMEM_CONFIG_ENABLED && mask_calls == previous + 1);
                    assert(peer_masks.size() == (dense ? 0U : static_cast<uint32_t>(world)));
                    assert(dense || peer_masks.front() == 0);
                    for (uint32_t peer = 1; peer < peer_masks.size(); ++peer)
                        assert(peer_masks[peer] == (combine ? first_hit_schedule::CombineQpMask(0, peer, world)
                                                            : deepep::udma_admission::PeerMask(0, peer, world)));
                    b.close();
                    a.close();
                    assert(!deepep::Session::busy());
                }
            }
        }
        setenv("DEEPEP_SHMEM_DENSE_QPS", "invalid", 1);
        fails([]() { deepep::Session s(0, 2, expected_bytes, "tcp://127.0.0.1:19091", 30, true); });
        assert(!deepep::Session::busy());
    } else if (mode == "qp-mask-fault") {
        unsetenv("DEEPEP_SHMEM_DENSE_QPS");
        fault = "masks";
        fails([]() { deepep::Session s(0, 2, expected_bytes, "tcp://127.0.0.1:19091", 30, true); });
        assert(mask_calls == 1 && allocations == 0 && !deepep_has_instances());
        fault.clear();
        deepep::Session session(0, 2, expected_bytes, "tcp://127.0.0.1:19091", 30, true);
        assert(session.sparse_qp_enabled() && mask_calls == 2);
        session.close();
        assert(!deepep::Session::busy());
    } else if (mode == "megamoe-urma" || mode == "megamoe-urma-elastic") {
        const bool dedicated = mode == "megamoe-urma";
        unsetenv("DEEPEP_SHMEM_DENSE_QPS");
        unsetenv("DEEPEP_MEGAMOE_RESOURCE_MODE");
        if (!dedicated) setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "elastic", 1);
        expected_world = 16;
        auto session = deepep::megamoe::create_runtime(0, expected_world, expected_bytes, "tcp://127.0.0.1:19091", 30,
                                                       false, "urma");
        assert(session->udma() && session->peer_access_error().empty());
        assert(qp_count == (dedicated ? 1 : 32) && mask_calls == 1);
        assert(shared_jetty == (dedicated ? ACLSHMEM_CONFIG_DISABLED : ACLSHMEM_CONFIG_ENABLED));
        assert(session->sparse_qp_enabled() == !dedicated && peer_masks.empty() == dedicated);
        session->close();
        fault = "no-udma";
        auto missing = deepep::megamoe::create_runtime(0, expected_world, expected_bytes, "tcp://127.0.0.1:19091", 30,
                                                       false, "urma");
        assert(missing->peer_access_error().find("without UDMA transport: 1") != std::string::npos);
        missing->close();
        assert(!deepep::Session::busy());
    } else if (mode == "megamoe-train") {
        // Training has its own range/window contract and shares process exclusion.
        expected_world = 768;
        expected_bytes = 3ULL << 30;
        fails([]() {
            deepep::Session s(0, 2, 2 << 20, "tcp://127.0.0.1:19091", 30, true, false, false, false, false, {}, true);
        });
        assert(!deepep::Session::busy());
        deepep::Session session(767, expected_world, expected_bytes, "tcp://127.0.0.1:19091", 30, false, false, false,
                                false, false, {}, true);
        assert(session.capacity() == expected_bytes && !session.udma());
        assert(session.workspace_address() == reinterpret_cast<uintptr_t>(session.workspace()));
        fails(create);
        session.close();
        session.close();
        assert(frees == 1 && finalized == 1 && !deepep::Session::busy());
    } else if (mode == "megamoe") {
        fails([]() { deepep::Session s(0, 256, 2 << 20, "tcp://127.0.0.1:19091", 30, false, true); });
        fails([]() { deepep::Session s(0, 2, 2ULL << 30, "tcp://127.0.0.1:19091", 30, false, true); });
        fails([]() { deepep::Session s(0, 2, 2 << 20, "tcp://127.0.0.1:19091", 30, true, true); });
        assert(!deepep::Session::busy() && allocations == 0);
        deepep::Session session(0, 2, 2 << 20, "tcp://127.0.0.1:19091", 30, false, true);
        assert(!session.udma() && qp_count == 0);
        assert(session.workspace_address() == reinterpret_cast<uintptr_t>(session.workspace()));
        assert(session.rank() == 0 && session.world() == 2);
        session.close();
        fails([&]() { session.workspace_address(); });
        assert(!deepep::Session::busy());
        auto mte = deepep::megamoe::create_runtime(0, expected_world, expected_bytes, "tcp://127.0.0.1:19091", 30,
                                                   false, "mte");
        assert(!mte->udma() && qp_count == 0 && mask_calls == 0);
        mte->close();
        assert(!deepep::Session::busy());
    } else if (mode == "invalid") {
        fails([]() { deepep::Session s(0, 2, 3, "x", 0); });
        assert(!deepep::Session::busy() && allocations == 0);
    } else if (mode == "init-fault") {
        init_status = -1;
        fails(create);
        assert(!deepep_has_instances() && finalized == 0);
    } else if (mode == "allocation-fault" || mode == "memset-fault") {
        allocation_failure = mode == "allocation-fault";
        memset_status = mode == "memset-fault" ? -1 : 0;
        fails(create);
        assert(!deepep::Session::busy() && finalized == 1);
        assert(frees == (allocation_failure ? 0 : 1));
    } else if (mode == "foreign") {
        initialized = 2;
        fails(create);
        assert(finalized == 0 && allocations == 0);
    } else if (mode == "abandoned") {
        {
            auto session = create();
            assert(!session.closed());
        }
        assert(deepep_has_instances() && finalized == 0 && frees == 0);
    } else {
        auto session = create();
        current_context = &another_context;
        fails([&]() { session.close(); });
        assert(finalized == 0 && frees == 0);
        current_context = &context_token;
        if (mode == "close-fault") {
            finalize_status = -1;
            fails([&]() { session.close(); });
            assert(!session.closed() && deepep_has_instances() && frees == 1);
            fails([&]() { session.close(); });
            fails([&]() { session.barrier(); });
            assert(finalized == 1 && frees == 1);
            return 0;
        }
        session.barrier();
        session.close();
        session.close();
        assert(session.closed() && !deepep::Session::busy() && frees == 1);
        fails([&]() { session.barrier(); });
        auto next = create();
        next.close();
        assert(frees == 2);
    }
}
