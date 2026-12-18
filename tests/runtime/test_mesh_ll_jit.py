"""Exercise the Mesh LL host bridge, its 17 device arguments and pre-SHMEM registration without an NPU."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2] / "csrc"


@pytest.mark.parametrize("dynamic", [False, True], ids=["acl-bytes", "registered-module"])
def test_mesh_ll_dispatch_launch_abi_and_preparation(tmp_path, dynamic):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Requires a C++20 host compiler")
    includes = tmp_path / "runtime"
    includes.mkdir()
    (includes / "jit.hpp").write_text(
        r"""
#pragma once
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include "kernels/dispatch/low_latency/launch.hpp"
using aclrtStream = void*;
extern "C" void deepep_jit_launch_dispatch_server_dedup_kernel(uint32_t, void*, void* const*);
namespace deepep::jit {
inline unsigned builds = 0, launches = 0;
inline bool shmem_active = false, registration_locked = false, wrong_entry = false;
inline std::mutex mutex;
struct Options { aclrtStream stream; int num_blocks, num_ubuf_bytes; };
struct Runtime {
    struct Kernel {
        void check_entry(std::string_view e) {
            assert(e == "dispatch_server_dedup_kernel");
            if (wrong_entry) throw std::runtime_error("bad entry");
        }
    };
    auto compile(std::string_view name, std::string_view source) {
        assert(name == "dispatch_mesh_ll" && source == "#include <kernels/dispatch/low_latency.cpp>\n");
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        assert(registration_locked && !shmem_active);
#endif
        ++builds;
        return std::make_shared<Kernel>();
    }
    void launch(std::shared_ptr<Kernel> k, Options o, const EpServerDedupKernelArgs& a) {
        assert(k && o.stream == reinterpret_cast<void*>(7) && o.num_blocks == 64 && o.num_ubuf_bytes == 0);
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
        void* argv[] = {const_cast<EpServerDedupKernelArgs*>(&a)};
        deepep_jit_launch_dispatch_server_dedup_kernel(o.num_blocks, o.stream, argv);
#else
        // Raw ACL packs the single trivially-copyable object as bytes.
        std::array<uint64_t, 16> words{};
        std::memcpy(words.data(), &a, sizeof(words));
        for (unsigned i = 0; i < words.size(); ++i) assert(words[i] == 1 + i);
        uint32_t last{};
        std::memcpy(&last, reinterpret_cast<const char*>(&a) + 128, sizeof(last));
        assert(last == 17);
#endif
        ++launches;
    }
};
struct State {
    std::shared_ptr<Runtime> runtime = std::make_shared<Runtime>();
    std::shared_ptr<Runtime::Kernel> low_latency_dispatch;
};
inline State states[2];
inline unsigned context = 0;
inline State& current_state() { return states[context]; }
}
"""
    )
    (includes / "jit_preload.hpp").write_text(
        r"""
#pragma once
namespace deepep {
struct PreloadLock {
    PreloadLock() {
        if (jit::shmem_active) throw std::runtime_error("SHMEM already active");
        jit::registration_locked = true;
    }
    ~PreloadLock() { jit::registration_locked = false; }
};
}
"""
    )
    device = (ROOT / "kernels/dispatch/low_latency.cpp").read_text()
    declaration = re.search(r"void dispatch_server_dedup_kernel\((.*?)\)\s*\{", device, re.S).group(1)
    fields = [param.split()[-1] for param in declaration.split(",")]
    assert len(fields) == 17
    # Keep the production mixed thunk, substituting a Host probe for the Ascend launch expression.
    thunk = device[device.index('extern "C" DEEPEP_EXPORT const char* deepep_jit_entry_name()') :].split("#endif", 1)[0]
    thunk = thunk.replace("<<<blocks, DEEPEP_KERNEL_LAUNCH_UB(0), stream>>>(", "(blocks, stream, ")
    probe = "void dispatch_server_dedup_kernel(unsigned blocks, void* stream, " + declaration + ") {\n"
    probe += "assert(blocks == 64 && stream == reinterpret_cast<void*>(7));\n"
    assignments = []
    for i, field in enumerate(fields, 1):
        value = str(i) if field in ("reservedMagic", "instance_id") else f"reinterpret_cast<uint8_t*>({i})"
        probe += f"assert({field} == {value});\n"
        assignments.append(f"args.{field} = {value};")
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        '#include "ops/low_latency_jit.hpp"\n#define DEEPEP_EXPORT\nusing GM_ADDR = uint8_t*;\n'
        + probe
        + "}\n"
        + thunk
        + """
int main() {
    using namespace deepep;
    assert(std::string_view(deepep_jit_entry_name()) == "dispatch_server_dedup_kernel");
    auto rejected = [](auto f) { try { f(); return false; } catch (const std::runtime_error&) { return true; } };
    EpServerDedupKernelArgs args{};
"""
        + "\n".join(assignments)
        + """
    auto launch = [&] { ll_dispatch_jit::launch(reinterpret_cast<void*>(7), args); };
    assert(rejected(launch));
    jit::wrong_entry = true;
    assert(rejected(ll_dispatch_jit::prepare));
    assert(rejected(launch));
    jit::wrong_entry = false;
    ll_dispatch_jit::prepare();
    jit::shmem_active = true;
    ll_dispatch_jit::prepare();
    launch();
    assert(jit::builds == 2 && jit::launches == 1);
    jit::context = 1;
    assert(rejected(launch));
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    assert(rejected(ll_dispatch_jit::prepare));
#endif
    jit::shmem_active = false;
    ll_dispatch_jit::prepare();
    launch();
    assert(jit::builds == 3 && jit::launches == 2);
}
"""
    )
    binary = tmp_path / "mesh_ll"
    flags = ["-DDEEPEP_JIT_DYNAMIC_SHMEM"] if dynamic else []
    subprocess.run([compiler, "-std=c++20", *flags, f"-I{tmp_path}", f"-I{ROOT}", driver, "-o", binary], check=True)
    subprocess.run([binary], check=True, timeout=10)
