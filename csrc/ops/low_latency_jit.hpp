// Copyright (c) 2026, Lu Lu
#pragma once

#include "kernels/dispatch/low_latency/launch.hpp"
#include "runtime/jit.hpp"
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
#include "runtime/jit_preload.hpp"
#endif

namespace deepep::ll_dispatch_jit {
inline void prepare()
{
    std::lock_guard lock(jit::mutex);
    auto& state = jit::current_state();
    if (state.low_latency_dispatch) return;
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    PreloadLock before_shmem;
#endif
    auto kernel = state.runtime->compile("dispatch_mesh_ll", "#include <kernels/dispatch/low_latency.cpp>\n");
    kernel->check_entry("dispatch_server_dedup_kernel");
    state.low_latency_dispatch = std::move(kernel);
}

inline void launch(aclrtStream stream, const EpServerDedupKernelArgs& args)
{
    std::unique_lock lock(jit::mutex);
    auto& state = jit::current_state();
    if (!state.low_latency_dispatch) throw std::runtime_error("Mesh LL Dispatch must be prepared before launch");
    auto kernel = state.low_latency_dispatch;
    lock.unlock();
    // The raw ACL argument buffer matches the checked layout of EpServerDedupKernelArgs.
    // The mixed-module thunk unpacks the same object for the compiler-generated stub.
    state.runtime->launch(kernel, {.stream = stream, .num_blocks = 64, .num_ubuf_bytes = 0}, args);
}
}  // namespace deepep::ll_dispatch_jit
