# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Compile the production lifecycle against link-time fault-injection doubles."""

from pathlib import Path
import os
import shutil
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def lifecycle_binary(tmp_path_factory):
    return _build_lifecycle(tmp_path_factory, "-rdynamic")


def _build_lifecycle(tmp_path_factory, *options):
    root = Path(__file__).resolve().parents[2]
    compiler = shutil.which("g++")
    if sys.platform != "linux" or compiler is None or not (root / "csrc").is_dir():
        pytest.skip("Host lifecycle compilation requires Linux, g++ and source tree")
    binary = tmp_path_factory.mktemp("native-lifecycle") / "lifecycle"
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            *options,
            "-I" + str(root / "tests/runtime/stubs"),
            "-I" + str(root / "csrc"),
            "-I" + str(root / "experiments/megamoe/csrc"),
            str(root / "csrc/runtime/session.cpp"),
            str(root / "csrc/runtime/instances.cpp"),
            str(root / "experiments/megamoe/csrc/runtime/megamoe_session.cpp"),
            str(root / "tests/runtime/session_test.cpp"),
            "-ldl",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return binary


@pytest.mark.parametrize(
    "case",
    [
        "invalid",
        "init-fault",
        "allocation-fault",
        "memset-fault",
        "foreign",
        "abandoned",
        "close-fault",
        "normal",
        "multi-buffer",
        "multi-config",
        "multi-init-fault",
        "instance-limit",
        "udma",
        "qp-masks",
        "qp-mask-fault",
        "split-mesh",
        "split-ll",
        "megamoe",
        "megamoe-train",
        "megamoe-urma",
        "megamoe-urma-elastic",
        "low-latency",
        "ll-rank-bias-16",
        "ll-rank-bias-32",
        "ll-rank-bias-64",
        "ll-rank-bias-128",
        "ll-rank-bias-256",
        "ep16-small-workspace",
        "huge-normal",
        "huge-rounded",
        "huge-exact",
        "huge-ll-guard",
        "huge-mpi",
        "huge-abandoned",
        "huge-overflow",
        "huge-granularity",
        "huge-wrong-granularity",
        "huge-allocate",
        "huge-reserve",
        "huge-map",
        "huge-access",
        "huge-init",
        "huge-translate",
        "huge-unaligned",
        "huge-memset",
        "huge-finalize",
        "huge-unmap",
        "huge-release-address",
        "huge-free-physical",
    ],
)
def test_native_lifecycle_faults(lifecycle_binary, case):
    result = subprocess.run([lifecycle_binary, case], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_split_mesh_missing_host_state(tmp_path_factory):
    # Without -rdynamic, dlsym cannot find the test binary's SHMEM state (g_state).
    binary = _build_lifecycle(tmp_path_factory)
    result = subprocess.run([binary, "split-no-query"], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.fixture(scope="module")
def notify_wait_binary(tmp_path_factory):
    root = Path(__file__).resolve().parents[2]
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Notify host-wait regression requires a C++17 compiler")
    directory = tmp_path_factory.mktemp("notify-host-wait")
    source = directory / "wait.cpp"
    binary = directory / ("wait.exe" if sys.platform == "win32" else "wait")
    source.write_text(r"""
#include "direct/runtime/notify_host_wait.h"
#include <cassert>
#include <thread>
using ascend_deepep::runtime::NotifyHostWait;
int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string mode(argv[1]);
    NotifyHostWait control;
    uint32_t slots[3] = {0, 0, 0};
    if (mode == "ready") {
        slots[0] = 1; slots[1] = 8; slots[2] = 10;
        int64_t time = 0;
        auto counts = control.Wait(slots, 3, 1, 2, 4, &time);
        assert((counts == std::vector<int32_t>{0, 7, 9}));
        assert(time > 0);
        return 0;
    }
    if (mode == "publish") {
        std::thread publisher([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            for (size_t i = 0; i < 3; ++i) __atomic_store_n(slots + i, uint32_t(i + 1), __ATOMIC_RELEASE);
        });
        auto counts = control.Wait(slots, 3, 5, 2, 4);
        publisher.join();
        assert((counts == std::vector<int32_t>{0, 1, 2}));
        return 0;
    }
    if (mode == "timeout") {
        try { control.Wait(slots, 3, 0, 2, 4); assert(false); }
        catch (const std::runtime_error& e) {
            assert(std::string(e.what()).find("timed out waiting") != std::string::npos);
        }
        return 0;
    }
    if (mode == "invalid") {
        slots[0] = UINT32_MAX;
        try { control.Wait(slots, 1, 1, 2, 4); assert(false); }
        catch (const std::runtime_error& e) {
            assert(std::string(e.what()) == "invalid Notify host count");
        }
        return 0;
    }
    if (mode == "preabort") control.Abort();
    else slots[0] = 1; // abort while waiting for a later expert slot
    std::thread stopper;
    if (mode == "abort") stopper = std::thread([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        control.Abort(); control.Abort();
    });
    const auto start = std::chrono::steady_clock::now();
    try { control.Wait(slots, 3, mode == "preabort" ? 0 : 300, 2, 4); assert(false); }
    catch (const std::runtime_error& e) {
        assert(std::string(e.what()).find("[DEEPEP_NOTIFY_WAIT_ABORTED]") != std::string::npos);
    }
    if (stopper.joinable()) stopper.join();
    assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));
    // Late device publication must not clear the cancellation or reuse the buffer.
    slots[0] = slots[1] = slots[2] = 1;
    try { control.Wait(slots, 3, 1, 2, 4); assert(false); }
    catch (const std::runtime_error& e) {
        assert(std::string(e.what()).find("[DEEPEP_NOTIFY_WAIT_ABORTED]") != std::string::npos);
    }
    NotifyHostWait replacement;
    assert((replacement.Wait(slots, 3, 1, 2, 4) == std::vector<int32_t>{0, 0, 0}));
}
""")
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-pthread",
            "-I" + str(root / "csrc"),
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return binary


@pytest.mark.parametrize("case", ["ready", "publish", "timeout", "invalid", "preabort", "abort"])
def test_notify_host_wait_cancellation(notify_wait_binary, case):
    result = subprocess.run([str(notify_wait_binary), case], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    if case in ("preabort", "abort"):
        assert "DEEPEP_CPU_TIMEOUT" not in result.stderr
