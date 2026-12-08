#pragma once

#include <cstdint>

// Minimal host state declaration used by the CPU session harness.
struct aclshmem_device_host_state_t {
    int mype;
    int npes;
    uint32_t topo_list[512];
};
