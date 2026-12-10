"""CPU contracts for exported staging with aggregate GEMM and direct dual-QP PUTs."""

from pathlib import Path
from dataclasses import replace
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from . import test_multi_node_defaults as defaults
from .framework.cases import load_cases

COMPONENT = Path(__file__).resolve().parents[1]
tiles = defaults.tiles
native_defaults = defaults.native_defaults


def test_glm_exact_rows_and_original_balanced_route():
    from .reference.golden import route_matrix

    for case in load_cases(COMPONENT / "tests/cases/glm_ep16.json"):
        assert case.m == 65536
        assert (case.k, case.n) in (((4096, 2048), (4096, 4096)) if case.export else ((2048, 4096), (4096, 4096)))
        table = route_matrix(case)
        assert np.all(table.sum(axis=1) == case.m)
        assert np.all(table.reshape(16, 16, 18).sum(axis=(0, 2)) == case.m)
        original = route_matrix(replace(case, scenario=None))
        for source in range(case.ep_size):
            assert np.array_equal(original[source], original[0])
            assert np.array_equal(table[source], np.roll(original[source], source * case.local_experts))


def test_tune_uses_case_export_for_default_and_candidates(tiles, monkeypatch):
    from . import tune
    from .framework import worker

    case = load_cases(COMPONENT / "tests/cases/glm_ep16.json")[0]
    config = SimpleNamespace(workspace_data_bytes=tiles.LARGE_EP_WORKSPACE_BYTES, ranks_per_node=8, pipeline_chunks=-1)
    args = SimpleNamespace(candidates=2, top=1, iterations=10, repeats=5, reference_cache=None, peak_tflops=432)
    specs = []

    def candidates(spec, **kwargs):
        specs.append(spec)
        return [tiles.default_tiling(spec, aic_cores=kwargs["aic_cores"])]

    class Call:
        closed = False

        def __call__(self):
            pass

        def close(self):
            self.closed = True

    call = Call()
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(tiles, "candidates_for_case", candidates)
    monkeypatch.setattr(worker, "prepare", lambda *args, **kwargs: (call, None))
    monkeypatch.setattr(
        tune,
        "measure",
        lambda call, profile, *args: dict(tiling=profile, p50_us=3000, max_rank_us_per_repeat=[3000] * 5),
    )
    row, picked = tune.run_case(
        case,
        args,
        None,
        tiles,
        config,
        None,
        SimpleNamespace(synchronize=lambda: None),
        SimpleNamespace(get_rank=lambda: 0),
        32,
    )
    assert specs and all(spec["output_all_to_allv"] for spec in specs)
    assert picked.export and picked.tiling["export_core_count"] == 16
    assert row["case"]["export"] and row["selected_tiling"] == picked.tiling
    assert call.closed


def test_export_defaults_and_full_search_dimensions(tiles, native_defaults):
    inputs, expected = [], []
    for world in (16, 32, 64, 128):
        for k, n in ((4096, 2048), (4096, 4096), (2096, 4128)):
            for cores in (32, 36):
                spec = dict(
                    operator=tiles.ALL_TO_ALLV,
                    shape=dict(m=65536, k=k, n=n),
                    world_size=world,
                    expert_num=world * 18,
                    ranks_per_node=8,
                    workspace_bytes=tiles.LARGE_EP_WORKSPACE_BYTES,
                    output_all_to_allv=True,
                    pipeline_chunks=-1,
                )
                profile = tiles.default_tiling(spec, aic_cores=cores)
                space = tiles.default_search_space(spec, aic_cores=cores)
                assert space["workspace_stages"] == [2, 3]
                assert space["m_split"] == [1, 2, 4]
                assert 8 in space["export_core_count"] and 16 in space["export_core_count"]
                candidates = tiles.candidates_for_case(
                    spec, strategy="random", max_candidates=32, aic_cores=cores, seed=20261202
                )
                assert candidates[0] == profile
                for candidate in candidates:
                    tiles.validate_tiling(
                        spec["operator"],
                        candidate,
                        output_all_to_allv=True,
                        **spec["shape"],
                        world_size=world,
                        aic_cores=cores,
                        workspace_bytes=spec["workspace_bytes"],
                    )
                inputs.append(
                    " ".join(map(str, [0, 65536, k, n, world, world * 18, 8, cores, 1, -1, spec["workspace_bytes"]]))
                )
                expected.append(tuple(profile.values()))
    run = subprocess.run(
        [str(native_defaults)], input="\n".join(inputs) + "\n", text=True, capture_output=True, check=True, timeout=30
    )
    assert [tuple(map(int, line.split())) for line in run.stdout.splitlines()] == expected


def test_direct_qp_data_is_complete_before_export_signal(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    (tmp_path / "catlass").mkdir()
    (tmp_path / "catlass/catlass.hpp").write_text("""#pragma once
#include <cstdint>
#define CATLASS_HOST_DEVICE
#define CATLASS_DEVICE
#define __gm__
#define __ubuf__
""")
    (tmp_path / "shmem.h").write_text(r"""#pragma once
#include <array>
#include <cassert>
#include <cstring>
#include <vector>
constexpr int PIPE_S = 0;
namespace Sim {
struct Copy { void* dst; const void* src; size_t bytes; };
inline std::array<std::array<std::vector<Copy>, 2>, 128> pending;
inline std::vector<unsigned> quietOrder;
inline unsigned putCalls=0, getCalls=0;
}
template<class T, int Pipe>
void aclshmemx_udma_qp_put_nbi(T* dst, T* src, uint8_t*, uint32_t count,
                              uint32_t peer, uint32_t qp, uint32_t) {
    static_assert(Pipe == PIPE_S);
    assert(peer < 128 && qp < 2);
    Sim::pending[peer][qp].push_back({dst, src, count*sizeof(T)});
    ++Sim::putCalls;
}
template<class T, int Pipe>
void aclshmemx_udma_qp_get_nbi(T* dst, T* src, uint8_t*, uint32_t count,
                              uint32_t peer, uint32_t qp, uint32_t) {
    static_assert(Pipe == PIPE_S);
    assert(peer < 128 && qp < 2);
    Sim::pending[peer][qp].push_back({dst, src, count*sizeof(T)});
    ++Sim::getCalls;
}
inline void aclshmemx_udma_qp_quiet(uint32_t peer, uint32_t qp) {
    for (const auto& c : Sim::pending[peer][qp]) std::memcpy(c.dst, c.src, c.bytes);
    Sim::pending[peer][qp].clear();
    Sim::quietOrder.push_back(peer*2+qp);
}
""")
    source = tmp_path / "completion.cpp"
    source.write_text(r"""#include "catccos/comm/tile/udma_striped_peer.hpp"
#include <algorithm>
#include <cassert>
using namespace Catccos::Comm::Tile;
struct Block {
    bool open=true, ordinaryPending=true;
    unsigned finalized=0, intermediate=0;
    void FinalizeBlockLoop() { assert(open); open=false; ordinaryPending=false; ++finalized; }
    void CompleteForSignal() { assert(open); ordinaryPending=false; ++intermediate; }
};
int main() {
    assert(!UseStripedPeer(0, 7, 8) && UseStripedPeer(0, 8, 8));
    assert(!UseStripedPeer(0, 80, 0));
    for (auto peer : {8U, 31U, 80U, 127U}) {
        for (auto rows : {1U, 2U, 3U, 4U, 5U, 227U, 228U, 1536U}) {
            for (auto rowBytes : {2U, 32U, 8192U}) {
                for (bool last : {false, true}) {
                    std::vector<uint8_t> src(rows*rowBytes), dst(src.size(), 0);
                    for (size_t i=0; i<src.size(); ++i) src[i]=static_cast<uint8_t>(1+i%251);
                    Sim::quietOrder.clear();
                    StripedPutRows(dst.data(), src.data(), rows, rowBytes, peer);
                    assert(dst != src);  // Direct QPs have not completed.
                    Block block;
                    CompleteExportPeer(block, peer, true, last);
                    assert(dst == src);  // Safe to publish the receive counter now.
                    assert(Sim::quietOrder == std::vector<unsigned>({peer*2,peer*2+1}));
                    assert(block.finalized == unsigned(last) && block.intermediate == 0);
                    assert(block.open == !last);
                }
            }
        }
    }
    // Completing an intermediate peer must not drain the next peer or close the
    // MTE loop. Ordinary self/intra-node copies keep the existing completion path.
    std::vector<uint8_t> src(128,42), first(128,0), second(128,0);
    StripedPutRows(first.data(),src.data(),4,32,8);
    StripedPutRows(second.data(),src.data(),4,32,9);
    Block block;
    CompleteExportPeer(block,8,true,false);
    assert(first==src && second!=src && block.open);
    CompleteExportPeer(block,9,true,true);
    assert(second==src && !block.open && block.finalized==1);
    for (bool last : {false,true}) {
        Block ordinary;
        Sim::quietOrder.clear();
        CompleteExportPeer(ordinary,3,false,last);
        assert(!ordinary.ordinaryPending && ordinary.open==!last);
        assert(ordinary.finalized==unsigned(last) && ordinary.intermediate==unsigned(!last));
        assert(Sim::quietOrder.empty());
    }
    // A zero-payload final loop still releases its local MTE resources once.
    Block empty;
    CompleteExportPeer(empty,0,false,true);
    assert(empty.finalized==1 && !empty.open);
    // GETs use the same split, but must post reads and preserve adjacent bytes.
    for (auto peer : {8U, 31U, 80U, 127U}) {
        for (auto rows : {0U, 1U, 3U, 4U, 5U, 227U, 228U, 1536U}) {
            for (auto rowBytes : {2U, 32U, 8192U}) {
                const auto bytes=rows*rowBytes;
                std::vector<uint8_t> source(bytes+2,42), target(bytes+2,0);
                target.front()=17; target.back()=19;
                const auto putBefore=Sim::putCalls, getBefore=Sim::getCalls;
                Sim::quietOrder.clear();
                StripedGetRows(target.data()+1,source.data()+1,rows,rowBytes,peer);
                assert(Sim::putCalls==putBefore);
                assert(Sim::getCalls-getBefore==unsigned(rows>0)+unsigned(rows>=4));
                assert(std::all_of(target.begin()+1,target.end()-1,[](auto x){return x==0;}));
                FinishStripedPeer(peer);
                assert(std::all_of(target.begin()+1,target.end()-1,[](auto x){return x==42;}));
                assert(target.front()==17 && target.back()==19);
                assert(std::all_of(source.begin(),source.end(),[](auto x){return x==42;}));
                assert(Sim::quietOrder==std::vector<unsigned>({peer*2,peer*2+1}));
            }
        }
    }
    std::fill(first.begin(),first.end(),0);
    std::fill(second.begin(),second.end(),0);
    StripedGetRows(first.data(),src.data(),4,32,8);
    StripedGetRows(second.data(),src.data(),4,32,9);
    FinishStripedPeer(8);
    assert(first==src && second!=src);
    FinishStripedPeer(9);
    assert(second==src);
}
""")
    binary = tmp_path / ("completion.exe" if sys.platform == "win32" else "completion")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I" + str(tmp_path),
            "-I" + str(COMPONENT / "csrc/catccos_overlay/include"),
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], capture_output=True, check=True, timeout=20)
