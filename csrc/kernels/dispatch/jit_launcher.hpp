// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include "kernels/dispatch/core_policy.hpp"
#include "kernels/dispatch/jit_spec.hpp"
#include "kernels/dispatch/tiling.hpp"
#include "runtime/aiv_capacity.hpp"
#include "runtime/jit.hpp"
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
#include "runtime/jit_preload.hpp"
#endif

namespace deepep::dispatch_jit {
using Runtime = jit::Runtime;

struct Prepared {
    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<Runtime::Kernel> kernel;
    aclrtContext context;
    uint32_t num_blocks;
};

// Check the symbol before publishing a handle in the current ACL context.
inline void load_program(jit::ContextState& state)
{
    auto& runtime = *state.runtime;
    const auto code = generic_source();
    const auto& options = runtime.default_compiler_options;
    auto key = runtime.cache_key(code, options);
    double compile_ms = 0;
    const auto path = runtime.compile(kMeshKernelTag, code, key, options, &compile_ms);
    auto kernel = Runtime::Kernel::load(path, runtime.env);
    kernel->check_entry("dispatch_jit_kernel");
    state.mesh_module = {std::move(kernel), std::move(key), path.string(), compile_ms};
    ++state.mesh_load_count;
}

#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
inline void preload()
{
    std::lock_guard lock(jit::mutex);
    auto& state = jit::current_state();
    if (state.mesh_module.kernel) return;
    deepep::PreloadLock before_shmem;
    load_program(state);
}
#endif

inline Prepared prepare(uint32_t world)
{
    validate_world(world);
    const auto blocks = select_block_count(QueryAvailableVectorCores());
    std::lock_guard lock(jit::mutex);
    auto& state = jit::current_state();
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    if (!state.mesh_module.kernel) throw std::runtime_error("Mesh Dispatch module was not preloaded before SHMEM init");
#else
    if (!state.mesh_module.kernel) load_program(state);
#endif
    return {state.runtime, state.mesh_module.kernel, state.context, blocks};
}

inline void launch(const Prepared& prepared, aclrtStream stream, uint8_t* workspace, uint8_t* destinations,
                   uint8_t* forward, uint8_t* counts, uint8_t* weights, uint8_t* scales,
                   const ascend_deepep::DispatchTiling& tiling)
{
    static_assert(std::is_trivially_copyable_v<ascend_deepep::DispatchTiling>);
    validate_world(tiling.world);
    if ((scales != nullptr) != (tiling.fp8 != 0))
        throw std::invalid_argument("Dispatch scales do not match the payload format");
    aclrtContext context = nullptr;
    DJ_ACL_CHECK(aclrtGetCurrentContext(&context));
    DJ_HOST_ASSERT(context == prepared.context, "Dispatch JIT handle belongs to a different ACL context");
    prepared.runtime->launch(prepared.kernel,
                             {.stream = stream, .num_blocks = prepared.num_blocks, .num_ubuf_bytes = 192 * 1024},
                             workspace, destinations, forward, counts, weights, scales, tiling);
}

struct Metrics {
    uint32_t num_blocks;
    std::size_t context_load_count;
    std::string key, artifact;
    double compile_ms;
};

// Inspect an already prepared program without compiling or loading anything.
inline Metrics diagnostics(uint32_t world)
{
    validate_world(world);
    const auto blocks = select_block_count(QueryAvailableVectorCores());
    std::lock_guard lock(jit::mutex);
    const auto& state = jit::current_state();
    const auto& program = state.mesh_module;
    if (!program.kernel) throw std::runtime_error("Mesh Dispatch program has not been prepared");
    return {blocks, state.mesh_load_count, program.key, program.artifact, program.compile_ms};
}
}  // namespace deepep::dispatch_jit
