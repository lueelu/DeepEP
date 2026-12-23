"""CPU-only checks for the B0-derived physical data ring and its fallback paths."""

from types import SimpleNamespace
import ast
from pathlib import Path

import pytest

from .framework.catalog import tiling_module


@pytest.fixture
def tiles(monkeypatch):
    module = tiling_module()
    monkeypatch.setattr(module, "AB_VARIANT", 2)
    return module


def _spec(tiles, ep, forward, budget=512):
    return dict(operator=tiles.ALL_TO_ALLV if forward else tiles.GROUPED_MATMUL,
                world_size=ep, ranks_per_node=8 if ep > 8 else 0, expert_num=ep * 7,
                shape=dict(m=65536, k=3584 if forward else 3072, n=3072 if forward else 3584),
                workspace_bytes=budget << 20, pipeline_chunks=-1)


@pytest.mark.parametrize("ep", [16, 32, 64, 128])
@pytest.mark.parametrize("forward", [False, True])
def test_b_retains_every_two_slot_candidate_and_adds_only_fitting_rings(tiles, ep, forward):
    spec = _spec(tiles, ep, forward)
    options = dict(strategy="exhaustive", max_candidates=None, aic_cores=32)
    b = tiles.candidates_for_case(spec, **options)
    tiles.AB_VARIANT = 1
    a = tiles.candidates_for_case(spec, **options)
    assert {x["workspace_stages"] for x in a} == {2}
    assert [x for x in b if x["workspace_stages"] == 2] == a
    assert {x["workspace_stages"] for x in b} == {2, 3, 4}
    assert all(x["stage_rows"] % x["m0"] == 0 and
               x["workspace_stages"] * ep * x["stage_rows"] * 3584 * 2 <= spec["workspace_bytes"]
               for x in b)
    assert len({tiles.candidate_id(x) for x in b}) == len(b)


@pytest.mark.parametrize("forward", [False, True])
def test_b_capacity_and_fallback(tiles, forward):
    spec = _spec(tiles, 128, forward)
    op = spec["operator"]
    profile = dict(tiles.default_tiling(spec), workspace_stages=4, stage_rows=128, m0=128)
    kwargs = dict(world_size=128, **spec["shape"], workspace_bytes=512 << 20, ranks_per_node=8)
    assert tiles.validate_tiling(op, profile, **kwargs) == profile
    for chunks in (-1, 1, 2, 4):
        assert tiles.validate_tiling(op, profile, pipeline_chunks=chunks, **kwargs) == profile
    with pytest.raises(ValueError, match="workspace_stages"):
        tiles.validate_tiling(op, profile, **dict(kwargs, ranks_per_node=0))
    with pytest.raises(ValueError, match="capacity"):
        tiles.validate_tiling(op, dict(profile, stage_rows=256), **kwargs)
    large = dict(profile, stage_rows=256)
    assert tiles.validate_tiling(op, large, **dict(kwargs, workspace_bytes=1024 << 20)) == large
    if forward:
        with pytest.raises(ValueError, match="workspace_stages"):
            tiles.validate_tiling(op, profile, output_all_to_allv=True, **kwargs)
        with pytest.raises(ValueError, match="capacity"):
            tiles.validate_tiling(op, profile, **dict(kwargs, k=3585, workspace_bytes=448 << 20))
    else:
        with pytest.raises(ValueError, match="workspace_stages"):
            tiles.validate_tiling(op, profile, pipeline_chunks=0, **kwargs)
        fallback = dict(tiles.default_tiling(_spec(tiles, 64, False)), stage_rows=768, m0=128, workspace_stages=3)
        args = dict(kwargs, world_size=64, workspace_bytes=1024 << 20)
        assert tiles.validate_tiling(op, fallback, **args) == fallback
        with pytest.raises(ValueError, match="capacity"):
            tiles.validate_tiling(op, fallback, pipeline_chunks=0, **args)
    tiles.AB_VARIANT = 1
    with pytest.raises(ValueError, match="workspace_stages"):
        tiles.validate_tiling(op, profile, **kwargs)


@pytest.mark.parametrize("forward", [False, True])
def test_legacy_grid_unchanged_and_runtime_serialization(tiles, forward):
    spec = _spec(tiles, 8, forward, 400)
    b = tiles.default_search_space(spec)
    tiles.AB_VARIANT = 1
    assert tiles.default_search_space(spec) == b
    tiles.AB_VARIANT = 2
    src = Path(tiles.__file__).with_name("ops.py")
    fn = next(n for n in ast.parse(src.read_text(encoding="utf-8")).body
              if isinstance(n, ast.FunctionDef) and n.name == "_tiling_arguments")
    ns = {"validate_tiling": tiles.validate_tiling, "TILING_FIELDS": tiles.TILING_FIELDS}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), ns)
    spec = _spec(tiles, 64, forward)
    profile = dict(tiles.default_tiling(spec), workspace_stages=4)
    op, shape = spec["operator"], spec["shape"]
    args = (op, profile, SimpleNamespace(shape=(shape["m"], shape["k"])),
            SimpleNamespace(shape=(7, shape["k"], shape["n"])), 64, spec["workspace_bytes"])
    serialized = ns["_tiling_arguments"](*args, ranks_per_node=8, pipeline_chunks=2)
    assert serialized["tiling"] == [profile[key] for key in tiles.TILING_FIELDS[op]]
    with pytest.raises(ValueError, match="workspace_stages"):
        ns["_tiling_arguments"](*args, ranks_per_node=0)
