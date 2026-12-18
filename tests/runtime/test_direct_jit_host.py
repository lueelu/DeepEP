"""Compile the Direct and Mesh Host bridges and check Direct launches with mock drivers.

This verifies preparation transactions, context separation, ABI source checks,
and every argument passed by the two payload Dispatch C launch interfaces. It does not
establish actual Bisheng compilation, ACL loading, or NPU communication.
"""

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIRECT = ROOT / "csrc/direct"


@pytest.mark.skipif(sys.platform != "linux", reason="DeepJIT uses Linux Host headers")
def test_direct_runtime_compiles_with_private_deepjit_headers(tmp_path):
    """Compile both SHMEM modes using the same include order and namespace as the wheel."""
    cmake = shutil.which("cmake")
    compiler = shutil.which("g++") or shutil.which("clang++")
    generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles" if shutil.which("make") else None
    if not (cmake and compiler and generator):
        pytest.skip("Requires a host compiler, CMake and Ninja or Make")
    if not (ROOT / "third-party/deep_jit/include/deep_jit").is_dir():
        pytest.skip("Requires the locked DeepJIT checkout")

    # Compile the locked DeepJIT headers with the production Dispatch include rules.
    # Driver and Python bindings only need declarations for these object targets.
    for name in ("cmake", "csrc", "third-party"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=True)
    (tmp_path / "TorchConfig.cmake").write_text("set(Torch_FOUND TRUE)\n")
    stubs = ROOT / "tests/runtime/stubs"
    stream_header = tmp_path / "include/torch_npu/csrc/core/npu/NPUStream.h"
    stream_header.parent.mkdir(parents=True)
    stream_header.write_text(
        "#pragma once\n#include <acl/acl.h>\nnamespace c10_npu { aclrtStream getCurrentNPUStream(); }\n"
    )
    (tmp_path / "include/acl").mkdir()
    (tmp_path / "include/acl/acl_rt.h").write_text("#include <acl/acl.h>\n")
    (tmp_path / "include/pybind11").mkdir()
    (tmp_path / "include/pybind11/pybind11.h").write_text(
        "#pragma once\nnamespace pybind11 { struct gil_scoped_release {}; }\n"
        "int Py_IsInitialized();\nint PyGILState_Check();\n"
    )
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "libtorch_npu.so").touch()
    (tmp_path / "empty.cpp").touch()
    (tmp_path / "mesh.cpp").write_text(
        '#include "kernels/dispatch/jit_launcher.hpp"\n#include "ops/low_latency_jit.hpp"\n'
    )
    (tmp_path / "cache.cpp").write_text(
        """
#include "runtime/dispatch_jit/compiler.hpp"
#include "runtime/dispatch_jit/cache.hpp"
#include <cassert>
#include <iostream>

// Hold both processes just after their real cache miss, then use the OS lock.
static bool synchronize_misses = false;
extern "C" int __real_flock(int, int);
extern "C" int __wrap_flock(int fd, int op) {
    if (synchronize_misses && op == LOCK_EX) {
        synchronize_misses = false;
        std::cout << "miss" << std::endl;
        std::cin.get();
    }
    return __real_flock(fd, op);
}

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[3]) == "build") {
        const deep_jit::Env env("EP");
        const deep_jit::Config config(argv[2], "EP", "fixture", {std::filesystem::path(argv[2]) / "include"});
        deep_jit::ascend::CompilerOptions options;
        options.optimize_level = "2";
        options.arch = 3510;
        options.debug_info = env.get<bool>("JIT_KERNEL_DEBUG_INFO", false);
        options.bisheng_flags = std::vector<std::string>{"--cce-aicore-only", "-DMULTI_INSTANCE"};
        options.linker_flags = std::vector<std::string>{"-m", "aicorelinux"};
        deepep::jit::DispatchBackend(env).compile("fixture", argv[1], env, config, options);
        return 0;
    }
    if (argc == 2) {
        deep_jit::Parser parser({argv[1]}, {"kernels/", "common/"});
        std::string source;
        while (std::cin >> source)
            std::cout << deepep::jit::source_hash(parser, "#include <kernels/dispatch/" + source + ">") << std::endl;
        return 0;
    }
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    constexpr auto binary = "kernel.so";
#else
    constexpr auto binary = "kernel.o";
#endif
    const deep_jit::DiskCache cache({argv[1], argv[2]});
    const std::string mode = argc > 3 ? argv[3] : "";
    synchronize_misses = mode == "sync";
    bool compiled = false;
    double compile_ms = -1;
    try {
        const auto path = deepep::jit::cached_compile(cache, "dispatch", "01", &compile_ms,
            [&](const std::filesystem::path& tmp) {
                assert(!compiled);
                compiled = true;
                deep_jit::write_file_sync(tmp / binary, mode == "empty" ? "" : "compiled");
            });
        assert(compiled ? compile_ms > 0 : compile_ms == 0);
        assert(deep_jit::read(path / binary) == "compiled");
        assert(std::filesystem::is_regular_file(path / deep_jit::kCommitFileName));
    } catch (const std::filesystem::filesystem_error& error) {
        if (error.code() == std::errc::directory_not_empty || error.code() == std::errc::file_exists) return 2;
        throw;
    } catch (const deep_jit::exception::Exception& error) {
        if (mode == "empty" && std::string(error.what()).find("empty JIT binary") != std::string::npos) return 3;
        throw;
    }
    return compiled ? 1 : 0;
}
"""
    )
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.20)
project(direct_jit_host_headers LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(Torch_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(TORCH_NPU_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
add_library(_C STATIC EXCLUDE_FROM_ALL empty.cpp)
include(cmake/DispatchJit.cmake)
# Compile the optional debug path against the pinned DeepJIT API in both SHMEM modes.
set_property(SOURCE csrc/direct/jit/runtime.cpp APPEND PROPERTY COMPILE_DEFINITIONS DEEPEP_CLOS_DEBUG=1)
foreach(mode IN ITEMS fixed dynamic)
    add_library(${mode} OBJECT csrc/direct/jit/runtime.cpp mesh.cpp)
    target_compile_definitions(${mode} PRIVATE ASCEND_DEEPEP_ARCH=3510 EP_NUM_TOPK_IDX_BITS=64)
    add_executable(cache_${mode} cache.cpp)
    target_link_libraries(cache_${mode} PRIVATE ${CMAKE_DL_LIBS} pthread)
    target_link_options(cache_${mode} PRIVATE "LINKER:--wrap=flock")
    foreach(target IN ITEMS ${mode} cache_${mode})
        target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
        target_compile_features(${target} PRIVATE cxx_std_20)
        if(mode STREQUAL "dynamic")
            target_compile_definitions(${target} PRIVATE DEEPEP_JIT_DYNAMIC_SHMEM=1)
        endif()
        target_include_directories(${target} PRIVATE csrc/direct csrc include "${STUBS}")
        get_target_property(jit_sources ${target} SOURCES)
        deepep_apply_dispatch_jit(${target} ${jit_sources})
    endforeach()
    get_target_property(definitions ${mode} COMPILE_DEFINITIONS)
    if(NOT "deep_jit=deepep_dispatch_deepjit" IN_LIST definitions)
        message(FATAL_ERROR "Dispatch headers must have a private runtime namespace")
    endif()
endforeach()
"""
    )
    build = tmp_path / "build"
    configure = [
        cmake,
        "-G",
        generator,
        "-S",
        tmp_path,
        "-B",
        build,
        f"-DCMAKE_CXX_COMPILER={compiler}",
        f"-DSTUBS={stubs}",
    ]
    targets = [cmake, "--build", build, "--parallel", "2"]
    for command in (configure, targets):
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
        assert result.returncode == 0, result.stdout

    for mode in ("fixed", "dynamic"):
        _check_disk_cache(build / f"cache_{mode}", tmp_path / mode)
        for debug in (False, True):
            output = tmp_path / mode / ("debug" if debug else "default")
            _check_compile_command(build / f"cache_{mode}", output, mode, debug)

    probe = build / "cache_fixed"
    # Edit only the installed files. A quoted sibling or a ../ include must affect
    # its consumer without evicting a different program in the same backend.
    for name in (ROOT / "cmake/DispatchJitSources.txt").read_text().splitlines():
        target = tmp_path / "package" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "csrc" / name, target)
    for base, entries, changes in (
        ("", "dispatch_impl.hpp low_latency.cpp", [("kernels/notify/tiling.hpp", [True, False])]),
        (
            "direct",
            "dispatch.cpp dispatch_udma.cpp",
            [("kernels/dispatch/udma_dispatch_metadata.h", [False, True]), ("common/types.h", [True, True])],
        ),
    ):
        root = tmp_path / "package" / base

        def keys(root=root, entries=entries):
            return subprocess.check_output([probe, root], input=entries, text=True, timeout=15).splitlines()

        before = keys()
        for name, expected in changes:
            with (root / name).open("ab") as stream:
                stream.write(b"\n// edit")
            after = keys()
            assert [a != b for a, b in zip(before, after, strict=True)] == expected
            before = after


def _check_compile_command(probe, root, mode, debug):
    # Exercise both CANN layouts and the real command builder without a device compiler.
    home = root / "toolkit"
    tools = home / ("bin" if mode == "fixed" else "tools/bisheng_compiler/bin")
    tools.mkdir(parents=True)
    for name in ("bisheng", "ld.lld"):
        tool = tools / name
        tool.write_text(
            "#!/bin/sh\nset -eu\n"
            'if [ "$1" = --version ]; then echo fixture; exit 0; fi\n'
            'while [ "$1" != -o ]; do shift; done\nprintf object > "$2"\n'
        )
        tool.chmod(0o755)
    archive = root / ".libs/libshmem_device.a"
    archive.parent.mkdir()
    archive.touch()
    output = root / "build"
    output.mkdir()
    env = {**os.environ, "ASCEND_HOME_PATH": str(home), "EP_JIT_KERNEL_DEBUG_INFO": str(int(debug))}
    subprocess.run([probe, output, root, "build"], env=env, check=True, timeout=15)
    command = json.loads((output / "meta.json").read_text())["command"]
    flags = shlex.split(command)
    assert "-gembed-source" not in flags
    for flag in ("-g", "-gdwarf-5", "-gline-tables-only"):
        assert (flag in flags) == debug
    assert "--npu-arch=dav-3510" in command and "-DMULTI_INSTANCE" in command
    assert not list(output.glob("kernel.*.o"))
    if mode == "fixed":
        assert "--cce-aicore-only" in command and "ld.lld" in command and str(archive) not in command
        assert (output / "kernel.o").read_bytes() == b"object"
    else:
        assert "--cce-aicore-only" not in command and "--cce-fatobj-link" in command and str(archive) in command
        assert (output / "kernel.so").read_bytes() == b"object"


def _check_disk_cache(probe, root):
    cache, other = root / "cache", root / "other"
    slot = cache / "cache/dispatch.01"
    # Reject a failed build without poisoning the slot or leaving a temporary behind.
    assert subprocess.run([probe, cache, other, "empty"], timeout=15).returncode == 3
    assert not slot.exists() and not list((cache / "tmp").iterdir())

    # One builder, one peer. Subsequent read-only hits need no writable directory.
    workers = [
        subprocess.Popen([probe, cache, other, "sync"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) for _ in range(2)
    ]
    try:
        assert all(worker.stdout.readline() == b"miss\n" for worker in workers)
        for worker in workers:
            worker.stdin.close()
        assert sorted(worker.wait(timeout=15) for worker in workers) == [0, 1]
    finally:
        for worker in workers:
            worker.kill()
            worker.wait()
    subprocess.run([probe, other, cache], check=True, timeout=15)
    assert not other.exists()
    # A directory with an old binary and no commit marker must never win a rename race.
    (slot / ".committed").unlink()
    assert subprocess.run([probe, cache, other], timeout=15).returncode == 2
    assert not list((cache / "tmp").iterdir())


BACKEND_STUB = r"""
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
using aclrtContext = void*;
using aclrtStream = void*;
namespace fake {
inline aclrtContext context = reinterpret_cast<void*>(1);
inline int arch = 3510;
inline bool active = false, preload_locked = false;
inline unsigned lookups = 0, builds = 0, loads = 0, launches = 0;
inline std::string fail_build, fail_load, wrong_symbol, last_name, last_artifact;
inline std::map<std::string, std::string> artifacts;
inline std::vector<std::vector<uint8_t>> arguments;
inline void* stream = nullptr;
inline uint32_t blocks = 0, ub = 0;
template<class T> std::vector<uint8_t> bytes(const T& value) {
    std::vector<uint8_t> result(sizeof(value));
    std::memcpy(result.data(), &value, sizeof(value));
    return result;
}
}
inline int aclrtGetCurrentContext(aclrtContext* result) { *result = fake::context; return 0; }
#define DJ_ACL_CHECK(expr) do { if ((expr) != 0) throw std::runtime_error("ACL failure"); } while (0)
#define DJ_HOST_ASSERT(expr, ...) do { if (!(expr)) throw std::runtime_error("Host assertion"); } while (0)
namespace deep_jit {
struct Ascend {};
struct Config {
    Config(std::filesystem::path root, std::string prefix, std::string signature,
           std::vector<std::filesystem::path> includes, std::vector<std::string> prefixes) {
        assert(root == "/package" && prefix == "EP_DIRECT" && !signature.empty());
        assert(includes == std::vector<std::filesystem::path>{root / "jit/direct"});
        assert((prefixes == std::vector<std::string>{"kernels/", "common/"}));
    }
};
namespace ascend {
struct Kernel {
    std::string name, artifact;
    static std::shared_ptr<Kernel> load(const std::filesystem::path& path, int) {
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        assert(fake::preload_locked && !fake::active);
#endif
        const auto name = path.filename().string();
        if (fake::fail_load == name) throw std::runtime_error("load failed");
        ++fake::loads;
        return std::make_shared<Kernel>(Kernel{name, path.parent_path().filename().string()});
    }
    void check_entry(const std::string& expected) const {
        const auto actual = fake::wrong_symbol.empty() ? name : fake::wrong_symbol;
        if (actual != expected) throw std::runtime_error("wrong kernel symbol");
    }
};
}
struct Options {
    std::optional<std::vector<std::string>> bisheng_flags;
    std::vector<std::string> extra_bisheng_flags;
};
struct LaunchOptions {
    void* stream = nullptr;
    unsigned num_blocks = 0;
    unsigned num_ubuf_bytes = 0;
    unsigned num_launch_timeout_secs = 0;
};
template<class Backend> struct Runtime {
    using Kernel = ascend::Kernel;
    struct Device { int get_npu_arch() { return fake::arch; } } device;
    int env = 0;
    Options default_compiler_options;
    LaunchOptions default_launch_options;
    explicit Runtime(const Config&) {}
    std::shared_ptr<Kernel> compile(const std::string& name, const std::string& source) {
        const auto& flags = default_compiler_options.bisheng_flags.value();
        assert(std::find(flags.begin(), flags.end(), "-DMULTI_INSTANCE") != flags.end());
        assert(std::find(flags.begin(), flags.end(),
                         "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=" + std::to_string(ACLSHMEMI_HNS_1825_PI_ON_CHIP)) != flags.end());
        const auto& extra = default_compiler_options.extra_bisheng_flags;
        assert((std::find(extra.begin(), extra.end(), "-DDEEPEP_CLOS_DEBUG=1") != extra.end()) == bool(DEEPEP_CLOS_DEBUG));
        ++fake::lookups;
        if (fake::fail_build == name) throw std::runtime_error("compile failed");
        const auto hash = std::to_string(std::hash<std::string>{}(source));
        const auto artifact = name + "." + hash;
        if (!fake::artifacts.contains(artifact)) {
            ++fake::builds;
            fake::artifacts.emplace(artifact, source);
        }
        assert(fake::artifacts.at(artifact) == source);
        assert(source.find("static_assert(__builtin_offsetof") != std::string::npos);
        return Kernel::load(std::filesystem::path("/fake") / artifact / name, env);
    }
    template<class... Args> void launch(const std::shared_ptr<ascend::Kernel>& kernel,
                                       const LaunchOptions& options, const Args&... args) {
        ++fake::launches;
        fake::last_name = kernel->name;
        fake::last_artifact = kernel->artifact;
        fake::arguments = {fake::bytes(args)...};
        fake::stream = options.stream;
        fake::blocks = options.num_blocks;
        fake::ub = options.num_ubuf_bytes;
    }
};
}
namespace deepep::jit {
using Runtime = deep_jit::Runtime<deep_jit::Ascend>;
}
"""

HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>
#include <runtime/dispatch_jit/runtime.hpp>
#include <common/launch.h>
#include <common/types.h>
#include <jit/abi.hpp>
#include <jit/runtime.hpp>
#include <kernels/dispatch/jit_thunk.h>
using namespace ascend_deepep::direct_jit;
extern "C" uint64_t direct_aot_dispatch_split_abi_5();
static void mock_launcher(uint32_t blocks, void* stream, uint8_t* payload, uint8_t* tiling, uint64_t ffts) {
    assert(blocks == 13 && stream == fake::stream && payload == reinterpret_cast<uint8_t*>(0x100));
    const auto* td = reinterpret_cast<const ascend_deepep::DispatchTilingData*>(tiling);
    assert(td->instance_id == 17 && td->npu_timeout_cycles == 12345678 && ffts == 0x2012345678ULL);
    ++fake::launches;
}
DEEPEP_DIRECT_EXPORT_JIT_THUNK(test_payload, mock_launcher)
template<class F> void rejects(F action) {
    bool rejected = false;
    try { action(); } catch (const std::exception&) { rejected = true; }
    assert(rejected);
}
void wrapper_cases();
void launch_mte();
void launch_udma(bool token_schedule);
void reject_unready_mte_launch();
void reject_unready_udma_launch();
void reject_invalid_launches();
int main(int argc, char** argv) {
    assert(argc == 2);
    assert(direct_aot_dispatch_split_abi_5() ==
           ((uint64_t(sizeof(ascend_deepep::DispatchTilingData)) << 32) |
            uint64_t(sizeof(ascend_deepep::CombineTilingData))));
    const std::string mode = argv[1];
    if (mode == "shared-thunk") {
        uint8_t* payload = reinterpret_cast<uint8_t*>(0x100);
        ascend_deepep::DispatchTilingData td{};
        td.instance_id = 17;
        td.npu_timeout_cycles = 12345678;
        uint64_t ffts = 0x2012345678ULL;
        fake::stream = reinterpret_cast<void*>(0x42);
        void* values[]{&payload, &td, &ffts};
        assert(std::string(deepep_jit_entry_name()) == "test_payload");
        deepep_jit_launch_test_payload(13, fake::stream, values);
        assert(fake::launches == 1);
        return 0;
    }
    if (mode == "abi") { std::cout << abi_source(); return 0; }
    rejects([] { ensure_prepared("mte"); });
    reject_unready_mte_launch();
    initialize("/package", {"/package/jit/direct"}, "complete-source-sdk-signature");
    rejects([] { initialize("/package", {}, "another-signature"); });
    rejects([] { prepare("mesh_clos"); });
    assert(fake::builds == 0 && fake::launches == 0);
    if (mode == "schedule") {
        prepare("udma");
        launch_udma(false);
        const auto artifact = fake::last_artifact;
        fake::active = true;
        prepare("udma");
        launch_udma(true);
        assert(fake::builds == 1 && fake::loads == 1 && fake::last_artifact == artifact);
    } else if (mode == "lifecycle") {
        prepare("mte");
        fake::active = true;
        prepare("mte");  // The preloaded transport remains usable.
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        rejects([] { prepare("udma"); });
        assert(fake::loads == 1 && fake::lookups == 1);
        fake::active = false;
#endif
        prepare("udma");
        assert(fake::loads == 2);
    } else if (mode == "cache") {
        prepare("mte");
        assert(fake::builds == 1 && fake::loads == 1);
        ensure_prepared("mte");
        rejects([] { ensure_prepared("udma"); });
        for (int i = 0; i != 100; ++i) prepare("mte");
        assert(fake::lookups == 1 && fake::loads == 1);
        for (const auto& [name, code] : fake::artifacts)
            assert(name.find("udma") == std::string::npos);
        prepare("udma");
        assert(fake::builds == 2 && fake::loads == 2);
        ensure_prepared("mte");
        ensure_prepared("udma");
    } else if (mode == "compile-failure" || mode == "load-failure" || mode == "wrong-symbol") {
        const std::string failing = "direct_dispatch_kernel";
        if (mode == "compile-failure") fake::fail_build = failing;
        if (mode == "load-failure") fake::fail_load = failing;
        if (mode == "wrong-symbol") fake::wrong_symbol = "unrelated_kernel";
        rejects([] { prepare("mte"); });
        rejects([] { ensure_prepared("mte"); });
        rejects([] { ensure_prepared("udma"); });
        reject_unready_mte_launch();
        assert(fake::launches == 0);
        fake::fail_build.clear(); fake::fail_load.clear(); fake::wrong_symbol.clear();
        prepare("mte");
        ensure_prepared("mte");
        assert(fake::builds == 1 && fake::loads == (mode == "wrong-symbol" ? 2U : 1U));
    } else if (mode == "other-failure") {
        prepare("mte");
        fake::fail_build = "direct_dispatch_udma_kernel";
        rejects([] { prepare("udma"); });
        ensure_prepared("mte");
        rejects([] { ensure_prepared("udma"); });
        reject_unready_udma_launch();
        assert(fake::launches == 0);
        launch_mte();
        assert(fake::launches == 1);  // The already-ready MTE backend remains usable.
        fake::fail_build.clear();
        prepare("udma");
        ensure_prepared("udma");
        assert(fake::builds == 2);
    } else if (mode == "context") {
        prepare("udma");
        assert(fake::builds == 1 && fake::loads == 1);
        fake::context = reinterpret_cast<void*>(2);
        rejects([] { ensure_prepared("udma"); });
        reject_unready_udma_launch();
        prepare("udma");
        assert(fake::builds == 1 && fake::loads == 2);
        fake::context = reinterpret_cast<void*>(1);
        ensure_prepared("udma");
        prepare("udma");
        assert(fake::loads == 2);
    } else if (mode == "architecture") {
        fake::arch = 2201;
        rejects([] { prepare("mte"); });
        assert(fake::builds == 0);
        fake::arch = 3510;
        fake::context = nullptr;
        rejects([] { prepare("mte"); });
        assert(fake::builds == 0);
    } else if (mode == "wrappers") {
        prepare("mte"); prepare("udma");
        wrapper_cases();
        assert(fake::launches == 2);
        const auto builds = fake::builds, lookups = fake::lookups, loads = fake::loads;
        wrapper_cases();
        assert(fake::launches == 4);
        assert(fake::builds == builds && fake::lookups == lookups && fake::loads == loads);
        reject_invalid_launches();
        assert(fake::launches == 4);
    } else {
        assert(false);
    }
}
"""


def _wrapper_cases():
    """Compare raw Host launches with the original Bisheng call in each mixed-module thunk."""
    header = (DIRECT / "common/launch.h").read_text()
    declarations = [
        (name, parameters)
        for name, parameters in re.findall(r"ASCEND_DEEPEP_EXPORT void (\w+)\((.*?)\);", header, re.S)
        if name in {"direct_dispatch_kernel_do", "direct_dispatch_udma_plan_kernel_do"}
    ]
    device_sources = {
        "direct_dispatch_kernel_do": DIRECT / "kernels/dispatch/dispatch.cpp",
        "direct_dispatch_udma_plan_kernel_do": DIRECT / "kernels/dispatch/dispatch_udma.cpp",
    }
    lines = ["void wrapper_cases() {\n"]
    helpers = []
    invalid = []
    assert len(declarations) == 2
    for index, (name, parameters) in enumerate(declarations):
        source = device_sources[name].read_text()
        body = re.search(
            r"static void LaunchSharedPayload\(.*?\)\s*\{(.*?)\n\}",
            source,
            re.S,
        ).group(1)
        # The AOT-only trace launch can precede the kernel exported by the JIT thunk.
        (symbol,) = re.findall(r"DEEPEP_DIRECT_EXPORT_JIT_THUNK\((\w+),\s*LaunchSharedPayload\)", source)
        (original_args,) = re.findall(rf"\b{symbol}<<<.*?>>>\((.*?)\);", body, re.S)
        params = [re.search(r"(\w+)$", p.strip()).group(1) for p in parameters.split(",")]
        tiling = re.search(r"reinterpret_cast<ascend_deepep::(\w+)\*>\(tiling_host\)", body)
        lines.append("{\n")
        if tiling:
            lines.append(
                f"ascend_deepep::{tiling.group(1)} td; "
                f"std::fill_n(reinterpret_cast<unsigned char*>(&td), sizeof(td), {index + 1});\n"
            )
        values = {
            "block_dim": "uint32_t(13)",
            "stream": "reinterpret_cast<void*>(0x4321)",
            "ffts_addr": "uint64_t(0xfedcba9876543210ULL)",
        }
        for number, param in enumerate(params):
            if param not in values:
                values[param] = (
                    "reinterpret_cast<uint8_t*>(&td)"
                    if param == "tiling_host"
                    else f"reinterpret_cast<uint8_t*>({0x1000 + number * 32})"
                )
        call = ", ".join(values[param] for param in params)
        transport = "udma" if "udma" in name else "mte"
        helpers.append(
            f"void reject_unready_{transport}_launch() {{\n"
            f"ascend_deepep::{tiling.group(1)} td{{}};\n"
            f"rejects([&] {{ {name}({call}); }});\n}}\n"
        )
        if transport == "udma":
            lines.append("td.udma_token_schedule = 0;\n")
            helpers.append(
                f"void launch_udma(bool token_schedule) {{\nascend_deepep::{tiling.group(1)} td{{}};\n"
                f"td.udma_token_schedule = token_schedule;\n{name}({call});\n"
                "assert(fake::arguments.at(fake::arguments.size() - 2) == fake::bytes(td));\n}\n"
            )
        if transport == "mte":
            helpers.append(f"void launch_mte() {{\nascend_deepep::{tiling.group(1)} td{{}};\n{name}({call});\n}}\n")
        invalid.append("{\n" + f"ascend_deepep::{tiling.group(1)} td{{}};\n")
        for field, value in (("block_dim", "uint32_t(0)"), ("tiling_host", "nullptr")):
            args = ", ".join(value if param == field else values[param] for param in params)
            invalid.append(f"rejects([&] {{ {name}({args}); }});\n")
        invalid.append("}\n")
        lines.append(f"{name}({call});\n")
        expected = []
        for arg in original_args.split(","):
            arg = arg.strip()
            expected.append("fake::bytes(td)" if arg == "*td" else f"fake::bytes({values[arg]})")
        lines.append("assert(fake::arguments == std::vector<std::vector<uint8_t>>({" + ", ".join(expected) + "}));\n")
        lines.append(f'assert(fake::last_name == "{symbol}");\n')
        ub = 216 * 1024 - 64  # Ascend950 reserves the SIMT instance context in shared UB.
        lines.append(
            f"assert(fake::blocks == 13 && fake::ub == {ub} && fake::stream == reinterpret_cast<void*>(0x4321));\n"
        )
        lines.append("}\n")
    return "".join(lines) + "}\n" + "".join(helpers) + "void reject_invalid_launches() {\n" + "".join(invalid) + "}\n"


@pytest.fixture(scope="module", params=[False, True], ids=["fixed-meta", "dynamic-meta"])
def host_bridge(tmp_path_factory, request):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Requires a host C++ compiler")
    directory = tmp_path_factory.mktemp("direct-jit-host")
    stub = directory / "include/runtime/dispatch_jit/runtime.hpp"
    stub.parent.mkdir(parents=True)
    stub.write_text(BACKEND_STUB)
    preload = directory / "include/runtime/jit_preload.hpp"
    preload.write_text(
        "namespace deepep { struct PreloadLock {\n"
        '    PreloadLock() { if (fake::active) throw std::runtime_error("late load"); fake::preload_locked = true; }\n'
        "    ~PreloadLock() { fake::preload_locked = false; }\n"
        "}; }\n"
    )
    harness = directory / "harness.cpp"
    harness.write_text(HARNESS + _wrapper_cases())
    binary = directory / "host-bridge"
    flags = [
        compiler,
        *(["-DDEEPEP_JIT_DYNAMIC_SHMEM=1"] if request.param else []),
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DACLSHMEMI_HNS_1825_PI_ON_CHIP=" + str(int(request.param)),
        "-DDEEPEP_CLOS_DEBUG=" + str(int(request.param)),
        "-DASCEND_DEEPEP_ARCH=3510",
        "-DEP_NUM_TOPK_IDX_BITS=64",
    ]
    subprocess.run(
        [
            *flags,
            "-I" + str(directory / "include"),
            "-I" + str(DIRECT),
            "-I" + str(ROOT / "csrc"),
            str(DIRECT / "jit/runtime.cpp"),
            str(DIRECT / "kernels/abi.cpp"),
            str(harness),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return binary, flags, directory


@pytest.mark.parametrize(
    "case",
    [
        "cache",
        "schedule",
        "compile-failure",
        "load-failure",
        "wrong-symbol",
        "other-failure",
        "context",
        "architecture",
        "wrappers",
        "shared-thunk",
        "lifecycle",
    ],
)
def test_actual_host_bridge_with_fake_compiler_and_acl(host_bridge, case):
    binary, _, _ = host_bridge
    subprocess.run([str(binary), case], check=True, capture_output=True, text=True)


def test_generated_device_checks_cover_dispatch_tiling_and_reject_abi_mismatch(host_bridge):
    binary, flags, directory = host_bridge
    generated = subprocess.check_output([str(binary), "abi"], text=True)
    # Inspect the declarations after expanding the shared field list.
    types = subprocess.check_output(
        [*flags, "-I" + str(DIRECT), "-E", "-P", "-x", "c++", "-"], input="#include <common/types.h>\n", text=True
    )
    expected = set()
    for name, body in re.findall(r"struct alignas\(8\) (\w+) \{(.*?)\n\};", types, re.S):
        if name != "DispatchTilingData":
            assert f"sizeof(ascend_deepep::{name})" not in generated
            assert f"alignof(ascend_deepep::{name})" not in generated
            continue
        assert f"sizeof(ascend_deepep::{name})" in generated
        assert f"alignof(ascend_deepep::{name})" in generated
        expected.update((name, field) for field in re.findall(r"uint(?:32|64)_t\s+(\w+)", body))
    actual = set(re.findall(r"__builtin_offsetof\(ascend_deepep::(\w+), (\w+)\)", generated))
    assert expected and actual == expected
    source = directory / "device-abi.cpp"
    source.write_text(generated + "\nint main() {}\n")
    command = [*flags, "-I" + str(DIRECT), "-c", str(source), "-o", str(directory / "device-abi.o")]
    subprocess.run(command, check=True, capture_output=True, text=True)
    changed = generated.replace("DispatchTilingData, rank) == 0", "DispatchTilingData, rank) == 4")
    assert changed != generated
    source.write_text(changed)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0 and "static assertion failed" in result.stderr
