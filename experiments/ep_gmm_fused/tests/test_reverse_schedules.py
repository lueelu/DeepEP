"""Compile actual reverse schedule headers with host-only routing/annotation stubs."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

COMPONENT = Path(__file__).resolve().parents[1]


def test_reverse_round_and_chunk_schedules(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler required for production reverse schedules")
    (tmp_path / "catlass").mkdir()
    (tmp_path / "catlass/catlass.hpp").write_text(
        """#pragma once
#include <algorithm>
#include <cstdint>
#define CATLASS_HOST_DEVICE
#define CATLASS_DEVICE
template<class T> T Min(T a, T b) { return std::min(a, b); }
template<class T> T Max(T a, T b) { return std::max(a, b); }
template<class T> T CeilDiv(T a, T b) { return a / b + (a % b != 0); }
""",
        encoding="utf-8",
    )
    stub = tmp_path / "catccos/dgemm/alltoallv_allgather_problem_shape.hpp"
    stub.parent.mkdir(parents=True)
    stub.write_text(
        """#pragma once
#include <cstdint>
#include <vector>
namespace Catccos::DGemm {
struct AllToAllVAllGatherProblemShape {
    uint32_t peers, experts;
    const std::vector<uint32_t>* input;
    const std::vector<uint32_t>* output;
    uint32_t rankSize() const { return peers; }
    uint32_t epSize() const { return peers; }
    uint32_t localExpertNum() const { return experts; }
    uint32_t localTokensPerExpert(uint32_t i) const { return input->at(i); }
    uint32_t globalTokensPerLocalExpert(uint32_t i) const { return output->at(i); }
};
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / ("schedules.exe" if sys.platform == "win32" else "schedules")
    include = COMPONENT / "csrc/grouped_mat_mul_all_to_allv_udma/ascend950"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            f"-I{include}",
            str(COMPONENT / "tests/reverse_schedules.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    result = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=30)
    assert "3000 deterministic randomized scheduler cases" in result.stdout
