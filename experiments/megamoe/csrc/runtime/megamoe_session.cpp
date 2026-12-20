// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#include "runtime/megamoe_session.hpp"

#include <cstdlib>
#include <stdexcept>

#include "host/shmem_host_def.h"
#include "host_device/shmem_common_types.h"

namespace deepep::megamoe {
namespace {

SessionOptions options_for(bool bf16, const std::string& backend)
{
    SessionOptions options;
    if (bf16) {
        if (backend != "mte") {
            throw std::invalid_argument("MegaMoE BF16 training requires backend=mte");
        }
        options.megamoe_train = true;
        options.maximum_bytes = (1ULL << 63) - 1U;
        return options;
    }
    options.megamoe = true;
    if (backend == "mte") {
        options.maximum_bytes = Session::kMegaMoeCapacityLimit;
        return options;
    }
    const bool hybrid = backend == "hybrid";
    if (!hybrid && backend != "urma") {
        throw std::invalid_argument("MegaMoE backend must be mte, hybrid or urma");
    }

    // Hybrid uses the MTE window for dispatch, completion and fallback. Reserve
    // a dedicated UDMA QP where available, then select the transport per peer.
    options.udma = true;
    options.maximum_bytes = hybrid ? Session::kMegaMoeCapacityLimit : (32ULL << 30);
    options.required_peer_transports = ACLSHMEM_TRANSPORT_MTE;
    if (!hybrid) options.required_peer_transports |= ACLSHMEM_TRANSPORT_UDMA;
    options.dedicated_peer_qp = true;

    const char* resource_mode = std::getenv("DEEPEP_MEGAMOE_RESOURCE_MODE");
    if (resource_mode != nullptr && resource_mode[0] != '\0') {
        const std::string mode(resource_mode);
        if (mode == "elastic") {
            if (hybrid) throw std::invalid_argument("Hybrid Combine requires dedicated UDMA queues");
            options.dedicated_peer_qp = false;
        } else if (mode != "dedicated") {
            throw std::invalid_argument("DEEPEP_MEGAMOE_RESOURCE_MODE must be dedicated or elastic");
        }
    }
    return options;
}

}  // namespace

std::unique_ptr<Session> create_runtime(int rank, int size, uint64_t bytes, const std::string& endpoint,
                                        unsigned timeout, bool bf16, const std::string& backend)
{
    return std::make_unique<Session>(rank, size, bytes, endpoint, timeout, options_for(bf16, backend));
}

}  // namespace deepep::megamoe
