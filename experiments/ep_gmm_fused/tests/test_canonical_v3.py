"""Host-only regression coverage for the opt-in canonical benchmark."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from .framework import canonical_v3 as v3
from .framework.cases import load_cases, save_cases
from .reference.golden import route_matrix
from .tune import matched_cases


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / "python/deep_ep_experimental/ep_gmm_fused" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("world", [64, 128])
def test_only_canonical_cases_can_select_v3(world, tmp_path):
    assert all(not v3.enabled(c) for c in matched_cases(world))
    cases = list(v3.cases(world))
    assert len(cases) == 4
    path = tmp_path / "manifest.json"
    save_cases(path, cases)
    assert load_cases(path) == cases
    public = load("routing").build_global_route_matrix(65536, world, 896)
    import numpy as np

    for c in cases:
        table = route_matrix(c)
        v3.validate_route(c, table)
        assert sum(table[0]) == 65536
        assert table[0, 127] == 74 and table[0, 128] == 73
        with pytest.raises(ValueError):
            v3.validate_route(c, np.asarray(public))
        # A single changed pair can preserve all row and destination totals.
        bad = table.copy()
        bad[world-1, :2] += [-1, 1]
        with pytest.raises(ValueError):
            v3.validate_route(c, bad)
        for delta in (dict(m=131072), dict(preallocate=False), dict(route_device="cpu"),
                      dict(local_experts=1), dict(route="random"), dict(scenario=None)):
            with pytest.raises(ValueError):
                v3.validate_route(replace(c, **delta), table)


@pytest.mark.parametrize("world", [64, 128])
def test_search_seed_and_whole_grid(world):
    tiles = load("_tiling")
    for case in v3.cases(world):
        fwd = case.operator == "alltoallv_gmm"
        op = tiles.ALL_TO_ALLV if fwd else tiles.GROUPED_MATMUL
        shape = dict(m=case.m, k=case.k, n=case.n)
        spec = dict(operator=op, world_size=world, expert_num=896, shape=shape, workspace_bytes=512 << 20,
                    ranks_per_node=8, pipeline_chunks=2, output_all_to_allv=False)
        grid = tiles.candidates_for_case(spec, strategy="exhaustive", max_candidates=None, aic_cores=32)
        candidates, count = v3.candidates(case, grid, 512)
        assert len(candidates) == count == (24 if fwd else 8)
        assert candidates[0] == v3.seed(case)
        assert all(v3.compatible(case, t) and t["self_copy_cores"] == 1 for t in candidates)
        assert all(t["stage_rows"] * world * 2 * 3584 * 2 <= 512 << 20 for t in candidates)
        assert len({tiles.candidate_id(t) for t in candidates}) == count
        assert v3.candidates(case, grid, 2)[0][0] == candidates[0]
        if fwd and case.n == 3072:
            assert candidates[0]["stage_rows"] == (512 if world == 64 else 256)
        if not fwd:
            assert all(t["stage_rows"] == t["m0"] for t in candidates)


@pytest.mark.parametrize("world", [64, 128])
def test_private_dispatch_and_agreement(world, monkeypatch, tmp_path):
    tiles = load("_tiling")
    package = ModuleType("v3_test")
    package.__file__ = str(tmp_path / "__init__.py")
    monkeypatch.setitem(sys.modules, "v3_test._tiling", tiles)
    extension = tmp_path / "_C.so"
    extension.write_bytes(b"test")
    monkeypatch.setitem(sys.modules, "v3_test._C", SimpleNamespace(__file__=str(extension)))
    (tmp_path / "_build_info.json").write_text('{"canonical_v3": true}')
    rank = world - 1
    config = SimpleNamespace(rank=rank, world_size=world, ranks_per_node=8,
                             pipeline_chunks=-1, workspace_data_bytes=512 << 20)
    package.get_udma_config = lambda: config
    entries = []

    def gather(peers, entry):
        entries.append(entry)
        peers[:] = [entry] * world

    dist = SimpleNamespace(get_world_size=lambda: world, get_rank=lambda: rank,
                           get_backend=lambda: "gloo", all_gather=gather)
    npu = SimpleNamespace(current_device=lambda: 7, get_device_properties=lambda _: SimpleNamespace(cube_core_num=32))
    ops = SimpleNamespace(_uniform_forward_out=lambda *args: args, _canonical_reverse_out=lambda *args: args)
    torch = SimpleNamespace(ops=SimpleNamespace(deep_ep_ep_gmm_fused=ops), distributed=dist, npu=npu, int32=int,
                            tensor=lambda data, **kw: data, empty_like=lambda _: [], equal=lambda a, b: a == b)
    options = SimpleNamespace(candidates=512, top=4, iterations=10, repeats=5, peak_tflops=432)
    for case in v3.cases(world):
        table = route_matrix(case)
        received = int(table[:, -case.local_experts:].sum())
        fwd = case.operator == "alltoallv_gmm"
        x = SimpleNamespace(shape=(case.m if fwd else received, case.k))
        out = SimpleNamespace(shape=(received if fwd else case.m, case.n), is_contiguous=lambda: True)
        values = (case, rank, package, torch, "npu:7", table, x, "w", "local", "global", out)
        profile = v3.seed(case)
        alternative = dict(profile, local_copy_tile_rows=2 if profile["local_copy_tile_rows"] != 2 else 4)
        with v3.tuning_schedule([profile, alternative], options):
            call = v3.bind(*values)
        call.set_tiling(alternative)
        fields = tiles.TILING_FIELDS[tiles.ALL_TO_ALLV if fwd else tiles.GROUPED_MATMUL]
        prefix = (x, "w", "local", "global") + ((world, 896, received) if fwd else ())
        assert call() == prefix + (out, [alternative[k] for k in fields])
        with v3.tuning_schedule([alternative, profile], options):
            v3.bind(*values)
        assert entries[-1] != entries[-2]

    dist.all_gather = lambda peers, entry: peers.__setitem__(slice(None), [entry] * (world - 1) + [[]])
    with pytest.raises(RuntimeError, match="inconsistent"):
        v3.bind(*values)
    dist.all_gather = gather
    del ops._canonical_reverse_out
    with pytest.raises(RuntimeError, match="DEEPEP_EP_GMM_V3"):
        v3.bind(*values)


@pytest.mark.parametrize("name", ["v3_forward", "v3_reverse"])
def test_native_plan(name, tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    binary = tmp_path / (name + (".exe" if sys.platform == "win32" else ""))
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(ROOT / "tests" / (name + ".cpp")), "-o", str(binary)], check=True, timeout=90)
    subprocess.run([str(binary)], check=True, timeout=90)
