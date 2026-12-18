# SPDX-License-Identifier: BSD-3-Clause
"""Check Combine's MTE selection and count calls to the QP quiet stub on CPU."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


def test_split_mesh_combine(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("Combine schedule test requires a C++17 compiler")
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    code = (csrc / "kernels/combine/combine.cpp").read_text(encoding="utf-8")
    helpers = cpp_functions(code, "UseLocalMte", "CrossLogicalOwner", "CrossQuietPeerCount", "QuietCrossServerQps")
    (tmp_path / "combine.inc").write_text(helpers, encoding="utf-8")
    source = tmp_path / "combine.cpp"
    source.write_text(
        r"""
#include "kernels/combine/tiling.hpp"
#include "kernels/common.hpp"
#include <cassert>
#define __aicore__
using CombineTiling = ascend_deepep::PutCombineTiling;
struct CrossQuietPlan { unsigned count, peers[3]; };
namespace diagnostics { enum { Lane0QuietTicks, Lane1QuietTicks }; }
template<bool> struct Profile {
    unsigned Clock() { return 0; }
    void Elapsed(unsigned, unsigned) {}
};
unsigned drained[32][32]{};
void aclshmemx_udma_qp_quiet(unsigned peer, unsigned qp) { ++drained[peer][qp]; }
#include "combine.inc"

int main() {
    for (unsigned world = 2; world <= 512; world *= 2) {
        const unsigned rank = world - 1, begin = rank / 8 * 8;
        auto t = ascend_deepep::MakeCombineTiling(rank, world, 512, 2, 32, 64);
        for (unsigned mask = 0; mask < (1U << (rank - begin)); ++mask) {
            t.cross_host_lanes = mask;
            for (unsigned peer = begin; peer < rank; ++peer) {
                const bool mte = world >= 64 && !(mask & (1U << (peer - begin)));
                assert(UseLocalMte(t, peer) == mte);
                assert(UseLocalMte(t, peer - begin) == mte);
                if (!mte) assert(first_hit_schedule::CombineQpMask(rank, peer, world) & 1U);
            }
        }
    }
    auto t = ascend_deepep::MakeCombineTiling(0, 64, 512, 2, 32, 64);
    CrossQuietPlan plan{3, {8, 16, 24}};
    Profile<false> profile;
    QuietCrossServerQps(t, 10, plan, profile);
    t.shared_jetty = 0;
    QuietCrossServerQps(t, 10, plan, profile);
    for (unsigned qp = 4; qp < 6; ++qp) {
        assert(drained[8][qp] == 2 && drained[16][qp] == 1 && drained[24][qp] == 1);
    }
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "combine"
    subprocess.run([compiler, "-std=c++17", "-I", str(csrc), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
