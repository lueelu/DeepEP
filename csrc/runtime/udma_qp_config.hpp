// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "host/init/shmem_host_init.h"

namespace deepep::udma_admission {

// Both native modules configure the same SHMEM state. Only the first instance
// may change it, under InstanceLock and before entering SHMEM initialization.
inline void CheckQpConfig(int status, const char* operation)
{
    if (status != 0)
        throw std::runtime_error(std::string(operation) + " failed (status=" + std::to_string(status) + ")");
}

inline void ConfigureSparseQps(uint32_t count, uint32_t world, const std::vector<uint64_t>& masks)
{
    // An empty array would silently admit every QP on every peer.
    if (masks.empty() || masks.size() != world)
        throw std::invalid_argument("Sparse UDMA requires one QP mask per rank");
    CheckQpConfig(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, count), "aclshmemx_set_qp_num");
    CheckQpConfig(aclshmemx_set_udma_peer_qp_masks(masks.data(), world), "aclshmemx_set_udma_peer_qp_masks");
}

inline void ConfigureDenseQps(uint32_t count)
{
    // A failed first init can leave masks installed. SHMEM rejects shrinking
    // the bank to one or two QPs while those masks still select higher bits.
    CheckQpConfig(aclshmemx_set_udma_peer_qp_masks(nullptr, 0), "aclshmemx_set_udma_peer_qp_masks");
    CheckQpConfig(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, count), "aclshmemx_set_qp_num");
}

}  // namespace deepep::udma_admission
