// Copyright (c) 2026, Lu Lu
#pragma once

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "runtime/dispatch_jit/runtime.hpp"

namespace deepep::jit {
inline std::unique_ptr<deep_jit::Config> make_config(const std::string& root, const char* prefix,
                                                     const std::vector<std::string>& includes,
                                                     const std::string& signature)
{
    if (signature.empty()) throw std::invalid_argument("Missing Dispatch JIT dependency signature");
    // First include root is the installed backend. DeepJIT hashes only reachable
    // operator files there. The shared signature covers the toolchain and SDK.
    return std::make_unique<deep_jit::Config>(root, prefix, signature,
                                              std::vector<std::filesystem::path>(includes.begin(), includes.end()),
                                              std::vector<std::string>{"kernels/", "common/"});
}

inline std::shared_ptr<Runtime> make_runtime(const deep_jit::Config& config, std::vector<std::string> flags)
{
    auto runtime = std::make_shared<Runtime>(config);
    DJ_HOST_ASSERT(runtime->device.get_npu_arch() == 3510, "Dispatch JIT requires dav-3510");
    flags.insert(flags.end(), {"--cce-aicore-only", "--cce-auto-infer-kernel-type=false", "-DMULTI_INSTANCE",
                               "-DUSE_SIMT", "-DL2_CACHE_HINT"});
#ifdef ACLSHMEMI_HNS_1825_PI_ON_CHIP
    flags.push_back("-DACLSHMEMI_HNS_1825_PI_ON_CHIP=" + std::to_string(ACLSHMEMI_HNS_1825_PI_ON_CHIP));
#endif
    runtime->default_compiler_options.bisheng_flags = std::move(flags);
    runtime->default_launch_options.num_launch_timeout_secs = 0;
    return runtime;
}
}  // namespace deepep::jit
