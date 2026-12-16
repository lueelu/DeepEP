#pragma once

#include "compiler.hpp"
#include "cache.hpp"

namespace deepep::jit {

// Reuse DeepJIT's device, options, cache roots, compiler identity and launch path.
// Only Dispatch needs quoted project headers and a per-key inter-process build lock.
class Runtime final : private deep_jit::Runtime<DispatchBackend> {
    using Base = deep_jit::Runtime<DispatchBackend>;

public:
    using Base::default_compiler_options;
    using Base::default_launch_options;
    using Base::device;
    using Base::env;
    using Base::Kernel;
    using Base::launch;

    explicit Runtime(const deep_jit::Config& config) : Base(config)
    {
        hash_base.update(DEEPEP_DISPATCH_DEEPJIT_SIGNATURE);
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        hash_base.update("shmem-module");
#else
        hash_base.update("device-object");
#endif
    }

    std::string cache_key(const std::string& source, const CompilerOptions& options)
    {
        auto hash = hash_base;
        // Hash the same debug flags that Dispatch passes to Bisheng.
        hash.update(deep_jit::str::join(DispatchBackend::bisheng_flags(options)));
        hash.update(deep_jit::str::join(options.get_linker_flags()));
        return hash.update(options.get_post_hook_hash(config)).update(source_hash(parser, source)).get_hex_digest();
    }

    std::filesystem::path compile(const std::string& name, const std::string& source, const std::string& key,
                                  const CompilerOptions& options, double* compile_ms = nullptr) const
    {
        return cached_compile(disk_cache, name, key, compile_ms, [&](const std::filesystem::path& dir) {
            backend.compile(source, dir, env, config, options);
        });
    }

    std::filesystem::path compile_without_load(const std::string& name, const std::string& source)
    {
        return compile(name, source, cache_key(source, default_compiler_options), default_compiler_options);
    }

    std::shared_ptr<Kernel> compile(const std::string& name, const std::string& source)
    {
        return Kernel::load(compile_without_load(name, source), env);
    }
};
}  // namespace deepep::jit
