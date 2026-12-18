// Copyright (c) 2026, Lu Lu
#pragma once

#include <stdexcept>
#include "host/init/shmem_host_init.h"
#include "runtime/instances.hpp"

namespace deepep {
// The pinned SDK requires compiler-registered modules to be resident before
// SHMEM initialization. Use the same lock as Session and Direct construction:
// another thread must not initialize an arena between this check and dlopen.
class PreloadLock {
    InstanceLock lock_{instance_mutex()};

public:
    PreloadLock()
    {
        if (aclshmemx_init_status() != ACLSHMEM_STATUS_NOT_INITIALIZED)
            throw std::runtime_error("Dynamic SHMEM Dispatch module must be prepared before SHMEM initialization");
    }
};
}  // namespace deepep
