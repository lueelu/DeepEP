#pragma once

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>
#include "kernel.hpp"

namespace deepep::jit {

struct DispatchBackend {
    using Device = deep_jit::Ascend::Device;
    using Kernel = DispatchKernel;
    using CompilerOptions = deep_jit::Ascend::CompilerOptions;
    using LaunchOptions = deep_jit::Ascend::LaunchOptions;

    std::filesystem::path home;
    deep_jit::Ascend::CompilerInfo compiler_info;

    static std::vector<std::string> bisheng_flags(const CompilerOptions& options)
    {
        auto flags = options.get_bisheng_flags();
        // Embedding source breaks .file directives in CANN inline assembly. Keep the line tables.
        if (options.debug_info.value_or(false)) std::erase(flags, "-gembed-source");
        return flags;
    }

    static std::string quote(const std::string& value)
    {
        std::string result{"'"};
        for (char c : value) {
            if (c == '\'')
                result += "'\\''";
            else
                result += c;
        }
        return result + "'";
    }

    explicit DispatchBackend(const deep_jit::Env&)
    {
        home = deep_jit::get_env<std::string>("ASCEND_HOME_PATH");
        if (home.empty()) home = deep_jit::get_env<std::string>("ASCEND_TOOLKIT_HOME");
        DJ_HOST_ASSERT(!home.empty(), "Dispatch JIT requires ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME");
        home = std::filesystem::absolute(home).lexically_normal();
        // Use the same compiler layout as the AOT build, including older CANN releases.
        const auto tool = [this](const char* name) {
            auto path = home / "tools/bisheng_compiler/bin" / name;
            if (!deep_jit::is_executable(path)) path = home / "bin" / name;
            DJ_HOST_ASSERT(deep_jit::is_executable(path), "Missing executable: {}", path.string());
            return path;
        };
        compiler_info.path = tool("bisheng");
        compiler_info.linker_path = tool("ld.lld");
        compiler_info.version = deep_jit::call_external_command(quote(compiler_info.path.string()) + " --version");
        compiler_info.linker_version =
            deep_jit::call_external_command(quote(compiler_info.linker_path.string()) + " --version");
    }

    void compile(const std::string& source, const std::filesystem::path& dir, const deep_jit::Env& env,
                 const deep_jit::Config& config, const CompilerOptions& options) const
    {
        const bool verbose = env.get<bool>("JIT_DEBUG", false) || env.get<bool>("JIT_PRINT_COMPILER_COMMAND", false);
        const auto run = [&](const std::vector<std::string>& args) {
            auto command = "cd " + quote(dir.string()) + " &&";
            for (const auto& arg : args) command += " " + quote(arg);
            deep_jit::call_external_command(command, verbose);
            return command;
        };
        deep_jit::write_file_sync(dir / "kernel.asc", source);
        auto compile_args = bisheng_flags(options);
        compile_args.insert(compile_args.begin(), compiler_info.path.string());
        for (const auto& path : config.include_dirs) compile_args.emplace_back("-I" + path.string());
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        // Keep the SHMEM Host registrar and the device symbol in the same loadable module.
        const auto archive = config.get_python_path(".libs/libshmem_device.a");
        DJ_HOST_ASSERT(std::filesystem::is_regular_file(archive), "Missing SHMEM device archive: {}", archive.string());
        std::erase(compile_args, "--cce-aicore-only");
        compile_args.insert(compile_args.end(),
                            {"-xasc", "-std=c++17", "-dc", "-fPIC", "-DDEEPEP_JIT_SHARED_MODULE=1"});
        if (options.dump_asm.value_or(false)) compile_args.emplace_back("-save-temps=obj");
        constexpr auto object = "kernel.mixed.o";
        compile_args.insert(compile_args.end(), {"-c", "kernel.asc", "-o", object});
        const std::vector<std::string> link_args{compiler_info.path.string(),
                                                 "-shared",
                                                 "--cce-fatobj-link",
                                                 "--npu-arch=dav-" + std::to_string(*options.arch),
                                                 object,
                                                 archive.string(),
                                                 "-L" + archive.parent_path().string(),
                                                 "-lshmem",
                                                 "-L" + (home / "lib64").string(),
#if defined(__x86_64__)
                                                 "-L" + (home / "x86_64-linux/lib64").string(),
#else
                                                 "-L" + (home / "aarch64-linux/lib64").string(),
#endif
                                                 "-lruntime",
                                                 "-lascendcl",
                                                 "-ldl",
                                                 "-Wl,-z,relro,-z,now,-z,nodelete",
                                                 "-o",
                                                 "kernel.so"};
#else
        if (options.dump_asm.value_or(false)) {
            deep_jit::make_dirs(dir / "asm");
            auto asm_args = compile_args;
            asm_args.insert(asm_args.end(), {"-save-temps=obj", "kernel.asc", "-o", "asm/kernel.rel.o"});
            run(asm_args);
        }
        constexpr auto object = "kernel.rel.o";
        compile_args.insert(compile_args.end(), {"kernel.asc", "-o", object});
        auto link_args = options.get_linker_flags();
        link_args.insert(link_args.begin(), compiler_info.linker_path.string());
        link_args.insert(link_args.end(), {object, "-o", "kernel.o"});
#endif
        const auto command = run(compile_args);
        const auto link = run(link_args);
        deep_jit::safe_remove_all(dir / object);
        const deep_jit::json metadata = deep_jit::json::object_t{{"command", command + " && " + link},
                                                                 {"config", config.to_json()},
                                                                 {"compiler_info", compiler_info.to_json()},
                                                                 {"compiler_options", options.to_json()}};
        deep_jit::write_file_sync(dir / "meta.json", metadata.dump());
    }
};
}  // namespace deepep::jit
