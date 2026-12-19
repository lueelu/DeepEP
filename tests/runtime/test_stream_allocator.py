"""Run the production allocation guard with small Host stream and tensor doubles."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_dispatch_allocation_guards(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    for header in (
        "torch/extension.h",
        "torch_npu/csrc/core/npu/NPUGuard.h",
        "torch_npu/csrc/core/npu/NPUCachingAllocator.h",
    ):
        path = tmp_path / header
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    source = tmp_path / "probe.cpp"
    source.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <vector>
#define TORCH_CHECK(condition, ...) do { if (!(condition)) throw std::runtime_error("device"); } while (0)
namespace c10 {
using std::optional;
enum class DeviceType { PrivateUse1 };
}
namespace at { using IntArrayRef = std::initializer_list<int64_t>; struct Scalar {}; }
int current = 1, guards = 0, allocations = 0;
std::vector<int> records;
namespace torch {
struct TensorOptions { int device() const { return 0; } };
struct Tensor {
    int id = 0, stream = 0;
    bool defined() const { return id != 0; }
    int device() const { return 0; }
    const Tensor& storage() const { return *this; }
    int data_ptr() const { return id; }
    void zero_() const { assert(current == 1); }
    void fill_(at::Scalar) const { assert(current == 1); }
};
Tensor empty(at::IntArrayRef sizes, const TensorOptions&) {
    if (*sizes.begin() < 0) throw std::runtime_error("allocation");
    return {++allocations, current};
}
}
namespace c10_npu {
struct NPUStream {
    int id;
    int device() const { return 0; }
    int device_index() const { return 0; }
    static NPUStream unpack3(int id, int, c10::DeviceType) { return {id}; }
    bool operator!=(NPUStream other) const { return id != other.id; }
};
NPUStream getCurrentNPUStream() { return {current}; }
struct NPUStreamGuard {
    int saved = current;
    explicit NPUStreamGuard(NPUStream stream) { ++guards; current = stream.id; }
    ~NPUStreamGuard() { current = saved; }
};
namespace NPUCachingAllocator {
void recordStream(int id, NPUStream stream) {
    assert(current == 1 && stream.id == 1);
    records.push_back(id);
}
}
}
#include "ops/stream_allocator.h"

int main() {
    using ascend_deepep::ops::StreamAllocator;
    torch::Tensor a, b;
    torch::TensorOptions opts;
    StreamAllocator same(std::nullopt), explicit_same(1), other(2);
    same.EmptyBatch({{&a, {2}, opts}, {&b, {3}, opts}});
    explicit_same.Empty({4}, opts);
    assert(a.stream == 1 && b.stream == 1 && guards == 0 && records.empty());
    same.Record({torch::Tensor{42, 2}, std::nullopt});
    other.EmptyBatch({{&a, {4}, opts}, {nullptr, {5}, opts}, {&b, {0}, opts}});
    assert(a.stream == 2 && b.stream == 2 && guards == 1 && current == 1);
    assert(allocations == 5 && records == std::vector<int>({42, a.id, b.id}));
    auto scratch = other.EmptyOnExecutionStream({8}, opts);
    assert(scratch.stream == 1 && guards == 1 && current == 1 && records.size() == 3);
    other.Full({4}, {}, opts);
    other.Zeros({4}, opts);
    assert(guards == 3 && records.size() == 5 && current == 1);
    try {
        other.EmptyBatch({{&a, {4}, opts}, {&b, {-1}, opts}});
        assert(false);
    } catch (const std::runtime_error&) {
        assert(current == 1 && guards == 4);
    }
    // A nested stream scope must be restored, even for a normally same-stream allocator.
    current = 3;
    auto nested = same.Empty({4}, opts);
    assert(nested.stream == 1 && current == 3 && guards == 5 && records.size() == 5);
    auto packed = other.EmptyOnExecutionStream({8}, opts);
    assert(packed.stream == 1 && current == 3 && guards == 6 && records.size() == 5);
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / ("probe.exe" if os.name == "nt" else "probe")
    include = Path(__file__).resolve().parents[2] / "csrc/direct"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(tmp_path), "-I", str(include), str(source), "-o", str(exe)],
        check=True,
        timeout=120,
    )
    try:
        subprocess.run([str(exe)], check=True, timeout=30)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise
