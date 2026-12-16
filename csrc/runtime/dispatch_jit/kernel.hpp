#pragma once

#include <array>
#include <memory>
#include <utility>

// Both Dispatch extensions link libascendcl. Bind the ACL declarations directly
// so that CANN's versioned aliases resolve exactly as in the rest of DeepEP.
#include <deep_jit/utils/lazy.hpp>
#pragma push_macro("DJ_DECL_LAZY_DL_FUNCTION")
#undef DJ_DECL_LAZY_DL_FUNCTION
#define DJ_DECL_LAZY_DL_FUNCTION(handle, name) inline constexpr auto lazy_##name = &::name
#include <deep_jit/backend/ascend/driver.hpp>
#pragma pop_macro("DJ_DECL_LAZY_DL_FUNCTION")
#include <deep_jit/backend/ascend/backend.hpp>
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
#include "runtime/dispatch_shared_module.hpp"
#endif

namespace deepep::jit {

// The SDK mode is fixed when building the extension. Only the mixed module
// needs a Host entry to register its device symbols before SHMEM starts.
class DispatchKernel {
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    SharedModule module_;

public:
    explicit DispatchKernel(const std::filesystem::path& path) : module_(path) {}

    static std::shared_ptr<DispatchKernel> load(const std::filesystem::path& dir, const deep_jit::Env&)
    {
        return std::make_shared<DispatchKernel>(dir / "kernel.so");
    }

    void check_entry(const std::string& expected) const
    {
        DJ_HOST_ASSERT(module_.entry() == expected, "Unexpected Dispatch module entry: {}", module_.entry());
    }

    template <typename... Args>
    void launch(const deep_jit::ascend::LaunchOptions& options, const Args&... args) const
    {
        DJ_HOST_ASSERT(options.num_blocks.value_or(0) > 0 && options.stream.has_value(),
                       "Missing Dispatch launch options");
        DJ_HOST_ASSERT(options.num_launch_timeout_secs == 0, "Mixed modules use the native launch timeout");
        std::array<void*, sizeof...(Args)> argv{const_cast<void*>(static_cast<const void*>(&args))...};
        module_.launch(*options.num_blocks, *options.stream, argv.data());
        if (deep_jit::get_env<bool>("ASCEND_LAUNCH_BLOCKING", false)) DJ_ACL_CHECK(aclrtSynchronizeDevice());
    }
#else
    deep_jit::ascend::Kernel kernel_;
    std::string entry_;

public:
    static std::shared_ptr<DispatchKernel> load(const std::filesystem::path& dir, const deep_jit::Env&)
    {
        const auto binary = dir / "kernel.o";
        const auto names = deep_jit::ascend::Kernel::parse_kernel_names(binary);
        DJ_HOST_ASSERT(names.size() == 1, "Expected exactly one entry in {}", binary.string());
        auto result = std::make_shared<DispatchKernel>();
        result->entry_ = names.front();
        auto& kernel = result->kernel_;
        DJ_ACL_CHECK(aclrtBinaryLoadFromFile(binary.c_str(), nullptr, &kernel.binary_handle));
        DJ_ACL_CHECK(aclrtBinaryGetFunction(kernel.binary_handle, result->entry_.c_str(), &kernel.kernel_handle));
        return result;
    }

    void check_entry(const std::string& expected) const
    {
        DJ_HOST_ASSERT(entry_ == expected, "Unexpected Dispatch entry: expected {}, got {}", expected, entry_);
    }

    template <typename... Args>
    void launch(const deep_jit::ascend::LaunchOptions& options, const Args&... args) const
    {
        kernel_.launch(options, args...);
    }
#endif
};
}  // namespace deepep::jit
