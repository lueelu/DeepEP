"""Exercise the mixed-module loader against real ELF DSOs, without an Ascend SDK."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Uses the Linux dynamic loader")
def test_dispatch_shared_module_lifetime_entry_and_launch(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("Requires a host C++ compiler")
    include = Path(__file__).resolve().parents[2] / "csrc"
    fixture = tmp_path / "fixture.cpp"
    fixture.write_text(
        r"""
#include <cassert>
#include <cstdint>
extern "C" void lifecycle(char);
__attribute__((constructor)) static void on_load() { lifecycle('+'); }
__attribute__((destructor)) static void on_unload() { lifecycle('-'); }

#if MODE != 1
extern "C" const char* deepep_jit_entry_name() {
    if (MODE == 2) return "other_entry";
    if (MODE == 3) return "";
    return "dispatch_jit_kernel";
}
#endif
extern "C" void deepep_jit_launch_dispatch_jit_kernel(uint32_t blocks, void* stream, void* const* args) {
    assert(blocks == 64);
    auto* device_pointer = *static_cast<int* const*>(args[0]);
    auto value = *static_cast<const uint32_t*>(args[1]);
    assert(device_pointer == stream);
    *device_pointer += value;
    lifecycle('L');
}
""",
        encoding="utf-8",
    )
    modules = []
    for mode in range(4):
        module = tmp_path / f"mode-{mode}.so"
        subprocess.run([compiler, "-shared", "-fPIC", f"-DMODE={mode}", fixture, "-o", module], check=True, timeout=60)
        modules.append(module)
    resident = tmp_path / "resident.so"
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-DMODE=0", "-Wl,-z,nodelete", fixture, "-o", resident], check=True, timeout=60
    )

    driver = tmp_path / "driver.cpp"
    driver.write_text(
        r"""
#include <cassert>
#include <string>
#include "runtime/dispatch_shared_module.hpp"
using deepep::jit::SharedModule;
static std::string& log_entries = *new std::string;
extern "C" void lifecycle(char c) { log_entries += c; }
int main(int argc, char** argv) {
    assert(argc == 6);
    {
        SharedModule first(argv[1]);
        assert(first.entry() == "dispatch_jit_kernel");
        int result = 0;
        int* address = &result;
        uint32_t increment = 7;
        void* args[] = {&address, &increment};
        {
            SharedModule another(argv[1]);
            assert(log_entries == "+");
            another.launch(64, address, args);
        }
        assert(result == 7 && log_entries == "+L");
        increment = 11;
        first.launch(64, address, args);
        assert(result == 18 && log_entries == "+LL");
    }
    assert(log_entries == "+LL-");
    const char* expected[] = {"deepep_jit_entry_name", "deepep_jit_launch_other_entry", "Empty Dispatch module entry"};
    for (int i = 0; i < 3; ++i) {
        log_entries.clear();
        try {
            SharedModule invalid(argv[i + 2]);
            assert(false && "incorrect module accepted");
        } catch (const std::runtime_error& error) {
            assert(std::string(error.what()).find(expected[i]) != std::string::npos);
        }
        assert(log_entries == "+-");  // Non-resident fixture detects leaked dlopen references.
    }
    // Production modules are NODELETE: later SHMEM arena cycles use the original registered token.
    log_entries.clear();
    { SharedModule first(argv[5]); }
    { SharedModule second(argv[5]); }
    assert(log_entries == "+");
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "loader"
    # Export the fixture's lifecycle callback from the host executable.
    subprocess.run(
        [compiler, "-std=c++17", "-rdynamic", "-I", include, driver, "-ldl", "-o", binary], check=True, timeout=60
    )
    subprocess.run([binary, *modules, resident], check=True, timeout=30)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Uses the production Linux Host headers")
def test_preload_serializes_with_shmem_initialization(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("Requires a host C++ compiler")
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "guard.cpp"
    source.write_text(
        r"""
#include <atomic>
#include <cassert>
#include <thread>
#include "runtime/jit_preload.hpp"
std::recursive_mutex registry;
std::atomic<int> status{ACLSHMEM_STATUS_NOT_INITIALIZED};
extern "C" std::recursive_mutex* deepep_instance_mutex() { return &registry; }
int aclshmemx_init_status() { return status; }
int main() {
    {
        deepep::PreloadLock preload;
        std::thread racing_init([] {
            bool acquired = registry.try_lock();
            if (acquired) registry.unlock();
            assert(!acquired);
        });
        racing_init.join();
    }
    status = 1;
    try { deepep::PreloadLock late_load; return 1; } catch (const std::runtime_error&) {}
    status = ACLSHMEM_STATUS_NOT_INITIALIZED;
    deepep::PreloadLock after_finalize;
}
""",
        encoding="utf-8",
    )
    driver = tmp_path / "guard"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-I",
            root / "csrc",
            "-I",
            root / "tests/runtime/stubs",
            source,
            "-o",
            driver,
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([driver], check=True, timeout=30)
