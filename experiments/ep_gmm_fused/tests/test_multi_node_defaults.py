"""CPU coverage for topology selection and native/Python default-tiling parity."""

import ast
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from .framework.cases import load_cases
from .tune import matched_cases

COMPONENT = Path(__file__).resolve().parents[1]
PYTHON = COMPONENT / "python/deep_ep_experimental/ep_gmm_fused"


@pytest.fixture(scope="module")
def tiles():
    spec = importlib.util.spec_from_file_location("multi_node_tiling", PYTHON / "_tiling.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def node_width():
    # Exercise the production topology inference without importing torch/NPU.
    tree = ast.parse((PYTHON / "runtime.py").read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_node_width")
    namespace = {"os": os}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "runtime.py", "exec"), namespace)
    return namespace["_node_width"]


@pytest.mark.parametrize("world", [16, 32, 64, 128])
@pytest.mark.parametrize("width", [4, 8])
def test_contiguous_multi_node_world(node_width, monkeypatch, world, width):
    monkeypatch.delenv("DEEPEP_UDMA_RANKS_PER_NODE", raising=False)
    for rank in range(world):
        for name, value in dict(WORLD_SIZE=world, LOCAL_WORLD_SIZE=width, RANK=rank,
                                LOCAL_RANK=rank % width, GROUP_RANK=rank // width).items():
            monkeypatch.setenv(name, str(value))
        assert node_width(rank, world, tuple(range(world))) == width
    # An unrelated ProcessGroup cannot borrow WORLD's node layout.
    assert node_width(0, world, tuple(range(world, 2 * world))) == 0
    monkeypatch.setenv("DEEPEP_UDMA_RANKS_PER_NODE", str(width))
    assert node_width(0, world, tuple(range(world, 2 * world))) == width


def test_node_layout_overrides(node_width, monkeypatch):
    monkeypatch.setenv("DEEPEP_UDMA_RANKS_PER_NODE", "8")
    for world in (1, 2, 4, 8):
        assert node_width(0, world, tuple(range(world))) == 0
    for value, expected in [("0", 0), ("4", 4), ("8", 8), ("3", -1), ("16", -1), ("-1", -1), ("bad", -1)]:
        monkeypatch.setenv("DEEPEP_UDMA_RANKS_PER_NODE", value)
        assert node_width(0, 16, tuple(range(16))) == expected


def search_case(case, tiles):
    return dict(operator=tiles.ALL_TO_ALLV if case.operator == "alltoallv_gmm" else tiles.GROUPED_MATMUL,
                shape=dict(m=case.m, k=case.k, n=case.n), world_size=case.ep_size,
                expert_num=case.ep_size * case.local_experts, workspace_bytes=tiles.LARGE_EP_WORKSPACE_BYTES,
                ranks_per_node=8, pipeline_chunks=-1, output_all_to_allv=case.export)


def test_glm_measured_profiles(tiles):
    cases = load_cases(COMPONENT / "tests/cases/glm_ep16.json")
    assert len(cases) == 4
    expected = [
        (256, 256, 256, 32, 512, 2, 8, 1, 16, 4),
        (256, 256, 256, 32, 512, 2, 8, 1, 16, 4),
        (256, 256, 256, 1, 4, 256, 2, 1),
        (256, 256, 256, 1, 4, 256, 2, 1),
    ]
    for case, values in zip(cases, expected):
        spec = search_case(case, tiles)
        profile = tiles.default_tiling(spec, aic_cores=32)
        assert tuple(profile.values()) == values
        assert tiles.candidates_for_case(spec, max_candidates=2, aic_cores=32)[0] == profile
        if case.export:
            plain = tiles.default_tiling(dict(spec, output_all_to_allv=False), aic_cores=32)
            assert plain == dict(profile, export_core_count=0)


@pytest.mark.parametrize("world", [16, 32, 64, 128])
def test_previous_eight_shapes(tiles, world):
    cases = list(matched_cases(world))
    assert len(cases) == 8
    for case in cases:
        spec = search_case(case, tiles)
        profile = tiles.default_tiling(spec, aic_cores=32)
        assert (profile["m0"], profile["stage_rows"], profile["workspace_stages"]) == (256, 256, 2)
        tiles.validate_tiling(spec["operator"], profile, **spec["shape"], world_size=world, aic_cores=32,
                              workspace_bytes=spec["workspace_bytes"])


@pytest.fixture(scope="module")
def native_defaults(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler required for native/Python selection parity")
    directory = tmp_path_factory.mktemp("native-defaults")
    code = ['#include "tiling_validation.hpp"', '#include <iostream>', '#include <cstdint>',
            'namespace deepep::ep_gmm_fused {']
    for namespace, name in [("forward", "all_to_allv_grouped_mat_mul_udma"),
                            ("reverse", "grouped_mat_mul_all_to_allv_udma")]:
        source = (COMPONENT / f"csrc/{name}/ascend950/{name}.cpp").read_text(encoding="utf-8")
        # Compile the actual host selectors, omitting ATen and device launch code.
        begin, end = source.index("enum class KernelVariant"), source.index("TilingProfile ResolveTiling")
        code += [f"namespace {namespace} {{", source[begin:end], "}"]
    code += ['}', r'''
using namespace deepep::ep_gmm_fused;
int main() {
    uint32_t op, m, k, n, world, experts, width, cores, output;
    int chunks;
    uint64_t bytes;
    while (std::cin >> op >> m >> k >> n >> world >> experts >> width >> cores >> output >> chunks >> bytes) {
        if (op == 0) {
            auto t = forward::SelectTiling(m, k, n, world, experts, output, width, bytes);
            t.selfCopyCores = std::min(t.selfCopyCores, TilingValidation::MaxSelfCopyCores(world, cores));
            t.exportCoreCount = std::min(t.exportCoreCount, cores);
            std::cout << t.m0 << ' ' << t.n0 << ' ' << t.k0 << ' ' << t.commBlockM << ' ' << t.stageRows << ' '
                      << t.workspaceStages << ' ' << t.localCopyTileRows << ' ' << t.mSplit << ' '
                      << t.exportCoreCount << ' ' << t.selfCopyCores << '\n';
        } else {
            auto t = reverse::SelectTiling(k, n, world, experts, world > 8 && width > 0 && chunks != 0, bytes);
            t.selfCopyCores = std::min(t.selfCopyCores, TilingValidation::MaxSelfCopyCores(world, cores));
            t.localCopyTileRows = std::min(t.localCopyTileRows,
                                         TilingValidation::LocalCopyRowCapacity(n, TilingValidation::kCompiledUbBytes));
            if (t.stageRows == 0) {
                TilingValidation::GroupedMatMul requested{t.m0, t.n0, t.k0, t.commInterval,
                    t.localCopyTileRows, t.stageRows, t.workspaceStages, t.selfCopyCores};
                uint64_t rows = 0;
                const auto error = TilingValidation::ResolveGroupedStageRows(requested, n, world, cores, rows);
                const auto budget = t.workspaceStages == 3 ? std::min(bytes, uint64_t{400 * 1024 * 1024}) : bytes;
                if (error || rows > budget / sizeof(uint16_t) / t.workspaceStages / world / n) {
                    t.stageRows = t.m0;
                }
            }
            std::cout << t.m0 << ' ' << t.n0 << ' ' << t.k0 << ' ' << t.commInterval << ' '
                      << t.localCopyTileRows << ' ' << t.stageRows << ' ' << t.workspaceStages << ' '
                      << t.selfCopyCores << '\n';
        }
    }
}
''']
    source = directory / "defaults.cpp"
    source.write_text("\n".join(code), encoding="utf-8")
    binary = directory / ("defaults.exe" if sys.platform == "win32" else "defaults")
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I" + str(COMPONENT / "csrc"),
                    str(source), "-o", str(binary)], check=True, capture_output=True, timeout=60)
    return binary


def test_native_python_defaults_and_new_shapes(tiles, native_defaults):
    cases = [search_case(case, tiles) for world in (16, 32, 64, 128) for case in matched_cases(world)]
    cases += [search_case(case, tiles) for case in load_cases(COMPONENT / "tests/cases/glm_ep16.json")]
    cases += [dict(case, output_all_to_allv=False) for case in cases[-4:] if case['output_all_to_allv']]
    # Existing small-EP profiles and generic defaults still agree across Host/Python.
    for world, experts in ((1, 2), (2, 4), (4, 28), (8, 256)):
        for op in tiles.TILING_FIELDS:
            for m, k, n in ((17, 256, 512), (65536, 3584, 3072), (131072, 3584, 6144),
                            (131072, 2048, 1024), (131072, 2048, 512), (99, 3072, 3584),
                            (99, 6144, 3584), (99, 1024, 2048), (99, 512, 2048)):
                for export in ((False, True) if op == tiles.ALL_TO_ALLV else (False,)):
                    cases.append(dict(operator=op, shape=dict(m=m, k=k, n=n), world_size=world,
                                      expert_num=experts, ranks_per_node=0, output_all_to_allv=export,
                                      workspace_bytes=tiles.WORKSPACE_BYTES, pipeline_chunks=-1))
    # No shape allowlist: small/uneven rows, new experts, odd columns, and M128 capacity fallback.
    for op in tiles.TILING_FIELDS:
        for world, m, k, n, experts in [(16, 17, 2096, 4128, 9), (32, 1, 1536, 2176, 3),
                                        (128, 99, 8192, 8192, 19)]:
            cases.append(dict(operator=op, shape=dict(m=m, k=k, n=n), world_size=world, expert_num=world * experts,
                              ranks_per_node=8, workspace_bytes=tiles.LARGE_EP_WORKSPACE_BYTES, pipeline_chunks=-1))
    cases += [dict(case, ranks_per_node=0) for case in cases[-6:]]
    cases += [dict(case, pipeline_chunks=0) for case in cases[:8] if case["operator"] == tiles.GROUPED_MATMUL]
    inputs, expected = [], []
    for spec in cases:
        for cores in (1, 32, 36):
            shape = spec["shape"]
            values = [int(spec["operator"] == tiles.GROUPED_MATMUL), shape["m"], shape["k"], shape["n"],
                      spec["world_size"], spec["expert_num"], spec["ranks_per_node"], cores,
                      int(spec.get("output_all_to_allv", False)), spec["pipeline_chunks"], spec["workspace_bytes"]]
            inputs.append(" ".join(map(str, values)))
            profile = tiles.default_tiling(spec, aic_cores=cores)
            expected.append(tuple(profile.values()))
            tiles.validate_tiling(spec["operator"], profile, output_all_to_allv=spec.get("output_all_to_allv", False),
                                  **shape, world_size=spec["world_size"],
                                  aic_cores=cores, workspace_bytes=spec["workspace_bytes"])
    result = subprocess.run([str(native_defaults)], input="\n".join(inputs) + "\n", text=True,
                            check=True, capture_output=True, timeout=30)
    assert [tuple(map(int, line.split())) for line in result.stdout.splitlines()] == expected


def test_inverse_default_ignores_local_rows(tiles):
    spec = search_case(load_cases(COMPONENT / "tests/cases/glm_ep16.json")[2], tiles)
    expected = tiles.default_tiling(spec)
    for m in (0, 1, 65536, 131329):
        assert tiles.default_tiling(dict(spec, shape=dict(spec["shape"], m=m))) == expected
    with pytest.raises(ValueError, match="unsupported operator"):
        tiles.default_tiling(dict(spec, operator="unknown"))
