// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "jit/mega_moe_jit.hpp"

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <deep_jit/backend/ascend/backend.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/lazy.hpp>

#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"

#ifndef DEEPEP_MEGAMOE_PI_ON_CHIP
#define DEEPEP_MEGAMOE_PI_ON_CHIP 0
#endif
#ifndef DEEPEP_MEGAMOE_JIT_SIGNATURE
#error "DEEPEP_MEGAMOE_JIT_SIGNATURE must carry the bundled kernel source identity"
#endif

namespace deepep::megamoe {
namespace {

namespace fs = std::filesystem;
using Kernel = deep_jit::ascend::Kernel;
using LaunchOptions = deep_jit::ascend::LaunchOptions;

deep_jit::LazyInit<deep_jit::Runtime<deep_jit::Ascend>> urma_jit(nullptr);
bool mega_jit_ready = false;

void AppendInclude(const fs::path& path, std::vector<fs::path>& directories)
{
    fs::path normal = path.lexically_normal();
    if (fs::is_directory(normal)) directories.emplace_back(std::move(normal));
}

fs::path AscendHome(const std::string& requested)
{
    std::vector<fs::path> candidates;
    if (!requested.empty()) candidates.emplace_back(requested);
    const char* home = std::getenv("ASCEND_HOME_PATH");
    if (home != nullptr && *home != '\0') candidates.emplace_back(home);
    home = std::getenv("ASCEND_TOOLKIT_HOME");
    if (home != nullptr && *home != '\0') candidates.emplace_back(home);
    candidates.emplace_back("/usr/local/Ascend/ascend-toolkit/latest");
    candidates.emplace_back("/usr/local/Ascend/cann");
    for (const auto& candidate : candidates)
        if (fs::is_directory(candidate)) return fs::absolute(candidate).lexically_normal();
    throw std::runtime_error("MegaMoE JIT cannot find the CANN installation; set ASCEND_HOME_PATH");
}

fs::path TensorApiCommon(const fs::path& home)
{
    std::vector<fs::path> candidates = {
        home / "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common",
        home / "opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/common",
        home / "opp/vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/ascendc/common",
    };
    for (const auto& candidate : candidates)
        if (fs::is_regular_file(candidate / "tensor_api/tensor.h") ||
            fs::is_regular_file(candidate / "tensor_api/include/tensor_api/tensor.h"))
            return candidate;
    throw std::runtime_error(
        "MegaMoE JIT cannot find the Tensor API header tensor_api/tensor.h in the active CANN installation");
}

fs::path AscendArchDir(const fs::path& home)
{
    for (const char* sibling : {"aarch64-linux", "x86_64-linux", "arm64-linux"}) {
        const fs::path candidate = home / sibling;
        if (fs::is_directory(candidate / "asc/include")) return candidate;
    }
    return home / "aarch64-linux";
}

std::vector<std::string> UrmaJitFlags()
{
    std::vector<std::string> flags = {
        "-std=c++17",
        "--cce-auto-infer-kernel-type=false",
        "--cce-auto-sync=off",
        "--cce-disable-vf-stack-reserved-ubuf",
        "-DCATLASS_ARCH=3510",
        "-DASCEND_DEEPEP_DIRECT_TENSOR_INPUT=1",
        "-DASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP=1",
        "-DENABLE_TENSOR_API",
        "-DNOT_DYNAMIC_COMPILE",
        "-DHIGH_PERFORMANCE=1",
        "-DDETERMINISTIC_MODE=0",
        "-DL2_CACHE_HINT",
        "-DDEEPEP_MEGAMOE_URMA=1",
        "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=" + std::to_string(DEEPEP_MEGAMOE_PI_ON_CHIP),
    };
#ifdef DEEPEP_MEGAMOE_TIMER
    flags.emplace_back("-DDEEPEP_MEGAMOE_TIMER=1");
#endif
    return flags;
}

std::vector<fs::path> UrmaIncludeDirs(const std::string& package_root, const std::string& ascend_home)
{
    const fs::path root = fs::absolute(package_root).lexically_normal();
    const fs::path kernel_src = root / "_kernel_src";
    const fs::path mega_src = kernel_src / "megamoe";
    for (const char* required :
         {"urma/kernels/mega_moe_urma/mega_moe_urma_entry.hpp", "catlass/include", "catlass/examples/common"}) {
        if (!fs::exists(mega_src / required)) {
            throw std::runtime_error(
                "MegaMoE URMA JIT is missing bundled kernel sources: " + (mega_src / required).string() +
                "; reinstall the wheel built with DEEPEP_BUILD_MEGAMOE=ON");
        }
    }
    const fs::path home = AscendHome(ascend_home);
    const fs::path arch = AscendArchDir(home);
    const fs::path common = TensorApiCommon(home);
    std::vector<fs::path> directories;
    AppendInclude(mega_src / "urma", directories);
    AppendInclude(mega_src / "catlass/include", directories);
    AppendInclude(mega_src / "catlass/examples/common", directories);
    AppendInclude(kernel_src / "shmem/include", directories);
    AppendInclude(kernel_src / "shmem/src", directories);
    AppendInclude(kernel_src / "shmem/src/device", directories);
    AppendInclude(kernel_src / "shmem/src/device_simt", directories);
    AppendInclude(home / "include", directories);
    AppendInclude(home / "pkg_inc", directories);
    AppendInclude(home / "include/experiment/runtime", directories);
    AppendInclude(home / "pkg_inc/runtime", directories);
    AppendInclude(home / "include/op_common", directories);
    AppendInclude(home / "pkg_inc/op_common", directories);
    AppendInclude(home / "compiler/ascendc/act", directories);
    AppendInclude(arch / "asc/atcos", directories);
    AppendInclude(arch / "asc/include", directories);
    AppendInclude(arch / "asc/include/adv_api", directories);
    AppendInclude(arch / "asc/impl", directories);
    AppendInclude(common, directories);
    AppendInclude(common / "tensor_api", directories);
    AppendInclude(common / "tensor_api/include", directories);
    return directories;
}

void EnsureMegaJit()
{
    if (!mega_jit_ready) {
        throw std::runtime_error(
            "MegaMoE JIT is not initialized; import deep_ep_experimental.megamoe before the first launch");
    }
}

std::string UrmaSpec(const MegaMoeUrma::Config& config)
{
    return std::to_string(config.sourceRowCapacity) + ", " + std::to_string(config.hidden) + ", " +
           std::to_string(config.intermediate) + ", " + std::to_string(config.topk) + ", " +
           std::to_string(config.localExperts) + ", " + std::to_string(config.world) + ", " +
           std::to_string(config.topkWeightsType) + ", " + std::to_string(config.cubeCores) + ", " +
           std::to_string(config.vectorCores) + ", " + std::to_string(config.sharedMode);
}

std::string UrmaSource(bool shared, const std::string& spec)
{
    const char* flag = shared ? "true" : "false";
    std::string source =
        "#include <kernels/mega_moe_urma/mega_moe_urma_entry.hpp>\n\n"
        "extern \"C\" __schedmode__(1) __global__ __mix__(1, 2) void mega_moe_urma_jit("
        "MegaMoeUrma::Arguments args)\n{\n"
        "    // Copy by-value kernel arguments out of shared GM PARA_BASE onto each core's private stack.\n"
        "    MegaMoeUrma::Arguments local = args;\n"
        "    MegaMoeUrmaEntry::" +
        std::string(shared ? "SharedBody" : "RoutedBody") + "<" + spec + ">(local);\n}\n";
    for (uint32_t slot = 0; slot < 4U; ++slot) {
        source += "extern \"C\" __sk__ __mix__(1, 2) void mega_moe_urma_jit_sk" + std::to_string(slot) +
                  "(const MegaMoeUrma::Arguments* args, sk::SkSystemArgs* system_args)\n{\n"
                  "    MegaMoeUrmaEntry::MegaMoeUrmaSk<" +
                  std::string(flag) + ", " + std::to_string(slot) + ", " + spec + ">(args, system_args);\n}\n";
    }
    source +=
        "SK_BIND(mega_moe_urma_jit, 0, mega_moe_urma_jit_sk0, mega_moe_urma_jit_sk1, mega_moe_urma_jit_sk2, "
        "mega_moe_urma_jit_sk3);\n";
    return source;
}

std::shared_ptr<Kernel> CompileUrma(const MegaMoeUrma::Config& config, bool shared)
{
    EnsureMegaJit();
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = UrmaJitFlags();
    const std::string variant = shared ? "mega_moe_urma_shared" : "mega_moe_urma_routed";
    return urma_jit->compile(variant, UrmaSource(shared, UrmaSpec(config)), options);
}

LaunchOptions MegaLaunchOptions(uint32_t block_dim, uint32_t ub_bytes, void* stream)
{
    if (block_dim == 0 || ub_bytes == 0) {
        throw std::invalid_argument("MegaMoE JIT requires a positive block count and UB budget");
    }
    LaunchOptions options;
    options.stream = static_cast<aclrtStream>(stream);
    options.num_blocks = static_cast<int>(block_dim);
    // Ascend 950 SIMT runtime caps dynamicShareMemSize + static shareMemSize (2 KiB) <= maxSmSize (224 KiB).
    // All SIMT VFs access explicit UB offsets strictly below 220 KiB (Route < 58 KiB, Comm WQE < 216.5 KiB),
    // while Scalar/MTE stages continue to access full [0..248 KiB) usable UB.
    constexpr int kMaxSimtDynamicUbBytes = 220 * 1024;
    options.num_ubuf_bytes = static_cast<int>(ub_bytes) < kMaxSimtDynamicUbBytes ? static_cast<int>(ub_bytes)
                                                                                 : kMaxSimtDynamicUbBytes;
    return options;
}

}  // namespace

void init_mega_moe_jit(const std::string& package_root, const std::string& ascend_home)
{
    if (mega_jit_ready) return;
    const fs::path root = fs::absolute(package_root).lexically_normal();
    const deep_jit::Config urma_config(root, "MEGAMOE_URMA", DEEPEP_MEGAMOE_JIT_SIGNATURE,
                                       UrmaIncludeDirs(package_root, ascend_home), {"kernels/"});
    urma_jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::Ascend>>(
        [urma_config] { return std::make_shared<deep_jit::Runtime<deep_jit::Ascend>>(urma_config); });
    mega_jit_ready = true;
}

void warmup_mega_moe_urma_jit(const MegaMoeUrma::Config& config, bool shared)
{
    (void)CompileUrma(config, shared);
}

void launch_mega_moe_urma_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream, const MegaMoeUrma::Arguments* args)
{
    if (args == nullptr) throw std::invalid_argument("Missing URMA device arguments");
    const bool shared = args->sharedExperts != 0U;
    auto kernel = CompileUrma(args->config, shared);
    urma_jit->launch(kernel, MegaLaunchOptions(block_dim, ub_bytes, stream), *args);
}

}  // namespace deepep::megamoe
