"""Exercise the Mesh HT JIT host bridge with a fake compiler, ACL context and SHMEM session."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("dynamic", [False, True], ids=["fixed-meta", "dynamic-meta"])
def test_mesh_program_preparation_and_launch(tmp_path, dynamic):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Requires a host C++ compiler")
    stubs = tmp_path / "runtime"
    stubs.mkdir()
    state_header = (ROOT / "csrc/runtime/jit.hpp").read_text(encoding="utf-8")
    state_fields = state_header[
        state_header.index("struct MeshProgram {") : state_header.index("    explicit ContextState(")
    ]
    (stubs / "aiv_capacity.hpp").write_text(
        "#pragma once\ninline unsigned available_aivs = 64, capacity_queries = 0;\n"
        "inline unsigned QueryAvailableVectorCores() { ++capacity_queries; return available_aivs; }\n"
    )
    (stubs / "jit_preload.hpp").write_text(
        "#pragma once\n#include <stdexcept>\ninline bool shmem_active = false;\n"
        "namespace deepep { struct PreloadLock { PreloadLock() { if (shmem_active) "
        'throw std::runtime_error("SHMEM active"); } }; }\n'
    )
    (stubs / "jit.hpp").write_text(
        r"""
#pragma once
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include "kernels/dispatch/tiling.hpp"
using aclrtContext = void*;
using aclrtStream = void*;
inline aclrtContext active_context = reinterpret_cast<void*>(1);
inline int aclrtGetCurrentContext(aclrtContext* context) { *context = active_context; return 0; }
#define DJ_ACL_CHECK(expression) do { if ((expression) != 0) throw std::runtime_error("ACL"); } while (0)
#define DJ_HOST_ASSERT(expression, message) do { if (!(expression)) throw std::runtime_error(message); } while (0)
namespace deepep::jit {
struct Options { aclrtStream stream; uint32_t num_blocks, num_ubuf_bytes; };
struct Runtime {
    inline static unsigned loads = 0;
    inline static bool wrong_entry = false;
    struct Kernel {
        static std::shared_ptr<Kernel> load(const std::filesystem::path&, int) {
            ++loads;
            return std::make_shared<Kernel>();
        }
        void check_entry(const std::string& name) {
            if (wrong_entry || name != "dispatch_jit_kernel") throw std::runtime_error("unexpected symbol");
        }
    };
    int default_compiler_options{}, env{};
    unsigned compiles = 0, launches = 0;
    bool fail = false;
    std::string cache_key(const std::string& source, int) {
        return std::to_string(std::hash<std::string>{}(source));
    }
    std::filesystem::path compile(const std::string& tag, const std::string& source, const std::string& key, int, double* compile_ms) {
        *compile_ms = 12.5;
        ++compiles;
        if (fail) throw std::runtime_error("Bisheng failed");
        assert(tag == "dispatch_mesh_generic" && key == cache_key(source, 0));
        return std::filesystem::path("cache") / (tag + "." + key);
    }
    void launch(std::shared_ptr<Kernel> kernel, Options options, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                uint8_t*, uint8_t* scales, const ascend_deepep::DispatchTiling& tiling) {
        assert(kernel && options.num_blocks == 64 && options.num_ubuf_bytes == 192 * 1024);
        assert((tiling.fp8 != 0) == (scales != nullptr));
        ++launches;
    }
};
"""
        + state_fields
        + r"""
};
inline std::mutex mutex;
inline ContextState first{active_context, std::make_shared<Runtime>()};
inline ContextState second{reinterpret_cast<void*>(2), std::make_shared<Runtime>()};
inline ContextState& current_state() { return active_context == first.context ? first : second; }
}
""",
        encoding="utf-8",
    )
    source = tmp_path / "mesh.cpp"
    source.write_text(
        r"""
#include "kernels/dispatch/jit_launcher.hpp"
using namespace deepep;
using namespace dispatch_jit;
template<class F> bool rejected(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}
int main() {
    auto& rt = *jit::first.runtime;
    assert(rejected([] { diagnostics(2); }) && rt.compiles == 0);
    for (unsigned world : {0U, 1U, 3U, 1024U}) {
        assert(rejected([&] { prepare(world); }) && rt.compiles == 0);
    }
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    assert(rejected([] { prepare(2); }));
    preload();
    shmem_active = true;
    preload();
#endif
    capacity_queries = 0;
    auto handle = prepare(2);
    assert(capacity_queries == 1 && handle.num_blocks == 64);
    assert(handle.context == active_context && rt.compiles == 1);
    auto first = diagnostics(2);
    assert(first.compile_ms == 12.5);
    assert(first.context_load_count == 1 && first.num_blocks == 64 && !first.artifact.empty());
    assert(rt.compiles == 1 && Runtime::loads == 1);
    ascend_deepep::DispatchTiling t{};
    t.world = 2; t.topk = 2; t.hidden = 128;
    auto invoke = [&](uint8_t* weights, uint8_t* scales) {
        launch(handle, nullptr, nullptr, nullptr, nullptr, nullptr, weights, scales, t);
    };
    const auto queries = capacity_queries;
    invoke(nullptr, nullptr);
    assert(capacity_queries == queries);
    t.world = 32; t.topk = 4; t.hidden = 256; t.fp8 = 1; t.profile = 1;
    auto* data = reinterpret_cast<uint8_t*>(1);
    invoke(data, data);
    assert(rt.launches == 2 && rt.compiles == 1);
    assert(rejected([&] { invoke(data, nullptr); }) && rt.launches == 2);
    for (unsigned cores : {0U, 32U, 56U, 63U}) {
        available_aivs = cores;
        assert(rejected([] { prepare(2); }) && rejected([] { prepare(64); }));
        assert(rt.launches == 2 && rt.compiles == 1);
    }
    available_aivs = 72;
    for (unsigned world = 2; world <= 512; world *= 2) {
        t.world = world;
        assert(prepare(world).kernel == handle.kernel && diagnostics(world).key == first.key);
        invoke(data, data);
    }
    assert(rt.compiles == 1 && Runtime::loads == 1 && rt.launches == 11);
    assert(diagnostics(2).context_load_count == 1);
    t.world = 3;
    assert(rejected([&] { invoke(data, data); }) && rt.launches == 11);
    t.world = 2;
    active_context = jit::second.context;
    assert(rejected([&] { invoke(data, data); }));
    auto& other = *jit::second.runtime;
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    assert(rejected(preload) && other.compiles == 0);
    shmem_active = false;
    auto build = [] { preload(); };
#else
    auto build = [] { prepare(2); };
#endif
    other.fail = true;
    assert(rejected(build) && rejected([] { diagnostics(2); }));
    other.fail = false;
    Runtime::wrong_entry = true;
    assert(rejected(build) && rejected([] { diagnostics(2); }));
    Runtime::wrong_entry = false;
    assert(jit::second.mesh_load_count == 0);
    build();
    assert(prepare(2).kernel != handle.kernel && other.compiles == 3);
    assert(diagnostics(2).context_load_count == 1);
    // Simulate losing the handle. Loading the same key again must be observable.
    jit::second.mesh_module = {};
    build();
    assert(diagnostics(2).context_load_count == 2);
    active_context = jit::first.context;
    assert(prepare(2).kernel == handle.kernel);
    assert(diagnostics(2).context_load_count == 1);
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / ("mesh.exe" if sys.platform == "win32" else "mesh")
    flags = ["-DDEEPEP_JIT_DYNAMIC_SHMEM"] if dynamic else []
    subprocess.run(
        [compiler, "-std=c++20", *flags, "-I", str(tmp_path), "-I", str(ROOT / "csrc"), str(source), "-o", str(binary)],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=30)
