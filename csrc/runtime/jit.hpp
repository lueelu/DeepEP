// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "runtime/jit_config.hpp"

namespace deepep::jit {
inline std::mutex mutex;
inline std::unique_ptr<deep_jit::Config> configuration;

struct MeshProgram {
    std::shared_ptr<Runtime::Kernel> kernel;
    std::string key, artifact;
    double compile_ms = 0;
};

struct ContextState {
    aclrtContext context;
    std::shared_ptr<Runtime> runtime;
    std::shared_ptr<Runtime::Kernel> low_latency_dispatch;
    MeshProgram mesh_module;
    std::size_t mesh_load_count = 0;

    explicit ContextState(aclrtContext current, const deep_jit::Config& config)
        : context(current), runtime(make_runtime(config, {"-DCATLASS_ARCH=3510"}))
    {
    }
};
// Loaded kernel handles belong to their ACL context. Contexts must remain alive
// until process exit; destroying/recreating contexts in the same process is unsupported.
inline std::unordered_map<aclrtContext, std::unique_ptr<ContextState>> contexts;

inline void initialize(const std::string& library_root, const std::vector<std::string>& include_dirs,
                       const std::string& signature)
{
    std::lock_guard lock(mutex);
    if (configuration) throw std::runtime_error("DeepEP JIT is already configured");
    configuration = make_config(library_root, "EP", include_dirs, signature);
}

// The caller holds mutex: DeepJIT parser/memory-cache accesses are serialized.
inline ContextState& current_state()
{
    if (!configuration) throw std::runtime_error("DeepEP JIT must be initialized through deep_ep");
    aclrtContext context = nullptr;
    DJ_ACL_CHECK(aclrtGetCurrentContext(&context));
    DJ_HOST_ASSERT(context != nullptr, "Dispatch JIT requires an active ACL context");
    auto& state = contexts[context];
    if (!state) state = std::make_unique<ContextState>(context, *configuration);
    return *state;
}
}  // namespace deepep::jit
