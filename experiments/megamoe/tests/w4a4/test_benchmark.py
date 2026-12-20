"""Exercise the Flash benchmark through the fused API boundary without an NPU."""

import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from api_test_support import Tensor, quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, benchmark, golden, reference
from deep_ep_experimental.megamoe.backend import mte_config_supported

from . import EP, EXPERTS, config_path


def test_batch_plan_accepts_a4w4_override_and_rejects_unsupported_shapes(tmp_path, monkeypatch):
    launcher = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/batch_launch.py"))
    monkeypatch.setenv("CONDA_BASE", "/opt/conda")
    monkeypatch.setenv("CONDA_ENV", "test")
    monkeypatch.setenv("ASCEND_ENV", "/opt/cann/set_env.sh")
    monkeypatch.setenv("REMOTE_USER", "test")
    for key in ("SHARED_CODE", "MASTER_PORT", "SHMEM_PORT", "SSH_AUTH", "SSH_PORT"):
        monkeypatch.delenv(key, raising=False)
    hosts = tmp_path / "hosts.json"

    def plan(*options):
        args = launcher["parse_args"](
            [
                "--plan",
                "--hosts-file",
                str(hosts),
                "--config",
                "deepseek_v4_1",
                "--numerics",
                "deepgemm-a4w4",
                "--bs-values",
                "1,1024",
                *options,
            ]
        )
        hosts.write_text(
            json.dumps(dict(hosts=[f"192.0.2.{i + 1}" for i in range(args.ep_size // 8)])), encoding="utf-8"
        )
        return launcher["make_plan"](args)

    assert plan()["config"]["numerics"] == "deepgemm-a4w4"
    for world in (8, 16, 24, 32, 48, 64, 96, 128):
        assert len(plan("--ep-size", str(world))["hosts"]) * 8 == world
    with pytest.raises(ValueError, match="divisible"):
        plan("--ep-size", "128", "--config", str(config_path(448)))
    for opts in (("--bs-values", "1,1025"), ("--input", "bf16")):
        with pytest.raises(ValueError, match="A4W4 requires"):
            plan(*opts)


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("shared", [0, 1])
def test_native_a4w4_expert_partition(experts, shared):
    for world in range(1, 130):
        supported = mte_config_supported(world, experts, 1024, 6, 5120, 2304, "fp4xfp4", shared)
        assert supported == (2 <= world <= 128 and experts % world == 0 and experts // world <= 128)
    assert not mte_config_supported(8, 48, 1024, 6, 5120, 2304, "fp4xfp4", shared)
    assert not mte_config_supported(8, experts, 1025, 6, 5120, 2304, "fp4xfp4", shared)


@pytest.mark.parametrize("shared", [False, True])
def test_a4w4_contiguous_nchw_scale_upload(backend, monkeypatch, shared):
    weight = Tensor(np.zeros((1, 4, 64 if shared else 32)), "float8_e4m3fn" if shared else "uint8")
    scale = Tensor(np.arange(8).reshape(1, 4, 1, 2), "float8_e8m0fnu")
    scale.npu_format = 0
    casts = []

    def cast(t, fmt):
        casts.append((t.dtype, fmt))
        return t.clone()

    monkeypatch.setattr(sys.modules["torch_npu"], "npu_format_cast", cast)
    _, prepared = api._native_nd_pair((weight, scale), shared)
    assert casts == [("uint8", 2)] and prepared.dtype == "float8_e8m0fnu"
    np.testing.assert_array_equal(prepared.data, scale.data)
    scale.npu_format = 29
    with pytest.raises(ValueError, match="contiguous ND"):
        api._native_nd_pair((weight, scale), shared)
    scale.npu_format = 0
    with pytest.raises(ValueError, match="contiguous ND"):
        api._native_nd_pair((weight, scale.transpose(1, 3)), shared)
    assert len(casts) == 1


@pytest.mark.parametrize("preset", ["deepgemm-a4w4", "deepgemm-a8w4"])
def test_missing_routed_output_fails_even_with_correct_counts(tmp_path, monkeypatch, preset):
    # Enough rows to hide one omitted routed output in a rank average. Smaller
    # dense matrices keep the test cheap while preserving EP, top-k and seeds.
    bs = 512
    config = benchmark.load_config(config_path(EXPERTS[0]), str(bs), numerics=preset)
    config["model"].update(hidden=320, intermediate_hidden=320)
    spec = golden.prepare(config, EP, bs, [0], tmp_path, input_kind="fp8", routing="skewed", workers=1)
    expected, counts, _ = golden.load(tmp_path, spec, 0)
    original = reference.expert_forward

    def shared_only(x, w1, w2, **kwargs):
        if kwargs["route_weight"] is not None:
            return np.zeros_like(x)
        return original(x, w1, w2, **kwargs)

    monkeypatch.setattr(reference, "expert_forward", shared_only)
    wrong, recv, _ = golden.generate(config, spec, [0], workers=1)[0]
    np.testing.assert_array_equal(recv, counts)
    assert golden.compare(wrong, expected)["passed"]
    monkeypatch.setattr(Tensor, "numpy", lambda self: self.data, raising=False)
    monkeypatch.setattr(Tensor, "float", lambda self: self, raising=False)

    def check(values):
        return benchmark.accuracy(
            config,
            0,
            EP,
            bs,
            Tensor(values, "float32"),
            Tensor(recv, "int32"),
            0,
            "skewed",
            Tensor(7 + 2 * recv, "int32"),
            group=SimpleNamespace(all_gather=lambda report, stage: [report]),
            golden_dir=tmp_path,
            input_kind="fp8",
        )[0]

    clean = check(expected)
    assert clean["passed"] and clean["max_token_relative_rmse"] == 0
    single = expected.copy()
    single[0] = wrong[0]
    report = check(single)
    assert report["counts_equal"] and report["cumulative_counts_equal"]
    assert report["bad_elements"] == 0 and report["relative_rmse"] < report["relative_rmse_limit"]
    assert report["max_token_relative_rmse"] > report["token_relative_rmse_limit"] == 0.02
    assert report["worst_token_index"] == 0
    assert not report["passed"] and "token 0" in report["reason"]
    report = check(wrong)
    assert report["counts_equal"] and report["cumulative_counts_equal"]
    assert report["relative_rmse"] > 0.2 > report["relative_rmse_limit"] == 0.02
    assert not report["passed"] and "relative RMSE" in report["reason"]


def test_sampled_token_error_preserves_indices_and_tolerates_near_zero_noise(tmp_path, monkeypatch):
    config = benchmark.load_config(config_path(EXPERTS[0]), "17")
    spec = golden.contract(config, EP, 17, "fp8", "balanced", 3)
    selected = golden.token_indices(17, 3)
    values = np.full((17, config["model"]["hidden"]), 0.01, dtype=np.float32)
    values[8] = 0
    counts = np.zeros(EXPERTS[0] // EP, dtype=np.int64)
    golden.save(tmp_path, spec, 0, values[selected], counts, selected)
    monkeypatch.setattr(Tensor, "numpy", lambda self: self.data, raising=False)
    monkeypatch.setattr(Tensor, "float", lambda self: self, raising=False)

    def check(delta):
        values[8] = delta
        return benchmark.accuracy(
            config,
            0,
            EP,
            17,
            Tensor(values, "float32"),
            Tensor(counts, "int32"),
            3,
            group=SimpleNamespace(all_gather=lambda report, stage: [report]),
            golden_dir=tmp_path,
            input_kind="fp8",
        )[0]

    values[1] = 1  # Not sampled.
    report = check(2.0**-15)
    assert report["passed"] and report["token_rmse_atol"] == 2.0**-14
    assert report["max_token_relative_rmse"] == pytest.approx(0.01)
    assert report["worst_token_index"] == 8
    report = check(2.0**-13)
    assert not report["passed"] and report["relative_rmse"] < 0.02
    assert report["worst_token_index"] == 8 and "token 8" in report["reason"]
    report = check(np.nan)
    assert not report["finite"] and not report["passed"]
    assert report["worst_token_index"] == 8 and report["max_token_relative_rmse"] is None


@pytest.mark.parametrize(
    "experts,shared,prepared_mode",
    [(e, s, "a4w4") for e in EXPERTS for s in (0, 1)] + [(EXPERTS[-1], 1, "a8w4")],
)
def test_native_a4w4_benchmark(backend, tmp_path, monkeypatch, experts, shared, prepared_mode):
    config = benchmark.load_config(config_path(experts, shared), "3")
    local = experts // EP
    config.update(warmup=1, iters=1, alignment=dict(rows=1, cols=1, repeats=1))
    args = SimpleNamespace(
        input="fp8",
        routing="balanced",
        mode="perf",
        output_dir=tmp_path,
        timer=False,
        timer_ranks=None,
        measure_timer=False,
        clock_align=False,
        clock_align_lead_us=200000,
        check_tokens=0,
        relative_rmse=0.02,
    )
    group = api.StoreGroup(None, 0, EP, prefix="benchmark-test")
    group.all_gather = lambda value, stage: [value] * EP
    group.barrier = lambda stage: None
    monkeypatch.setenv("LOCAL_RANK", "0")
    local_world = max(n for n in range(1, 9) if EP % n == 0)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_world))
    (tmp_path / "_build_info.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(benchmark, "files", lambda package: tmp_path)
    torch = sys.modules["torch"]
    torch.from_numpy = lambda x: Tensor(x, x.dtype.name)
    torch.exp = lambda *args, **kwargs: None
    torch.npu = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(Tensor, "npu", lambda self: self, raising=False)

    copies = []

    def copy(target, source):
        assert target.dtype == source.dtype
        copies.append(source.dtype)
        np.copyto(target.data, source.data)

    monkeypatch.setattr(Tensor, "copy_", copy, raising=False)
    allocate = torch.empty
    torch.empty = lambda shape, dtype, device: allocate(shape, dtype, "npu:0" if device == "npu" else device)

    def empty_weights(experts, hidden, intermediate, seed, *, weight_bits=4):
        # Reserve shape-correct storage without materializing a full model.
        return tuple(
            (np.empty((experts, n, k * weight_bits // 8), np.uint8), np.empty((experts, n, k // 64, 2), np.uint8))
            for n, k in ((2 * intermediate, hidden), (hidden, intermediate))
        )

    monkeypatch.setattr(reference, "make_weights", empty_weights)
    calls = []

    class Plan(backend.ext.Plan):
        optimized_available = True
        last_launched_backend = "mte"

        def __init__(self, *args, is_a4w4, peer_put=False):
            assert is_a4w4 and args[13]  # route_weight_before_quant
            super().__init__(*args)
            self.is_a4w4 = prepared_mode == "a4w4"

        def forward(self, *args):
            calls.append(args)
            return args[13], Tensor(np.zeros(local), "int32")

    monkeypatch.setattr(backend.ext, "Plan", Plan)
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *args, **kwargs: 2 << 20)
    monkeypatch.setattr(benchmark, "collect_profile", lambda *a, **kw: [dict(name="MegaMoE", duration_us=1)])
    manifest = tmp_path / "rank_0/manifest.json"
    if prepared_mode != "a4w4":
        with pytest.raises(RuntimeError, match="Prepared a8w4 plan"):
            benchmark.run(args, config, group)
        assert not calls and not manifest.exists()
        return

    benchmark.run(args, config, group)
    assert len(calls) == 1
    launch = calls[0]
    assert launch[4].shape == (local, 4608, 2560) and launch[5].shape == (local, 5120, 1152)
    assert launch[6].shape == (local, 4608, 80, 2) and launch[7].shape == (local, 5120, 36, 2)
    assert launch[4].dtype == launch[5].dtype == "uint8"
    assert launch[6].dtype == launch[7].dtype == "float8_e8m0fnu"
    assert launch[13].shape == (3, 5120)
    assert launch[14:19] == (True, 10.0, None, None, False)
    assert copies.count("float8_e4m3fn") == shared
    if shared:
        assert launch[9].shape == (1, 4608, 5120) and launch[10].shape == (1, 5120, 2304)
        assert launch[11].shape == (1, 4608, 80, 2) and launch[12].shape == (1, 5120, 36, 2)
        assert launch[9].dtype == launch[10].dtype == "float8_e4m3fn"
        assert launch[11].dtype == launch[12].dtype == "float8_e8m0fnu"
    else:
        assert launch[9:13] == (None,) * 4
    x, ids, weights = benchmark.inputs(config, 0, 3, world=EP)
    np.testing.assert_array_equal(launch[2].data, ids)
    np.testing.assert_array_equal(launch[3].data, weights)
    for fp4 in [True, False] if shared else [True]:
        cols, scales = launch[-2:] if fp4 else launch[:2]
        data, scale = reference.quantize_deepgemm(x, fp4=fp4)
        np.testing.assert_array_equal(cols.data, data)
        np.testing.assert_array_equal(scales.data, scale)
    report = json.loads(manifest.read_text(encoding="utf-8"))
    assert report["api"] == "fp4_fp4_mega_moe"
    assert report["routed_mode"] == report["routed_gmm1"] == report["routed_gmm2"] == "a4w4"
    assert report["shared_mode"] == ("a8w8" if shared else None)
