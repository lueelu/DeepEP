"""CPU checks. Keep all ranks and routes, reduce H/I only for the dense matmuls."""

import numpy as np
import pytest

from deep_ep_experimental.megamoe import benchmark, golden, reference
from deep_ep_experimental.megamoe.benchmark import inputs, load_config

from . import BATCHES, EP, EXPERTS, SCENARIOS, config_path


def round_mx(x, *, fp4):
    """Independent arithmetic oracle using binade spacing instead of packed-code lookup."""
    blocks = x.reshape(-1, 32)
    peak = np.abs(blocks).max(axis=1, keepdims=True)
    ratio = peak * np.float32(1 / 7.25) if fp4 else np.maximum(peak, 1e-4) / 448
    fraction, exponent = np.frexp(ratio)
    scale = np.ldexp(np.ones_like(peak), exponent - (fraction == 0.5))
    scaled = blocks / scale
    _, power = np.frexp(scaled)
    step = np.ldexp(np.ones_like(peak), np.maximum(power - 2, -1) if fp4 else np.maximum(power - 4, -9))
    limit = 6 if fp4 else 448
    return (np.clip(np.rint(scaled / step) * step, -limit, limit) * scale).reshape(x.shape)


def projection(x, w1, w2, weight=None, *, fp4=False):
    first = reference.bf16(round_mx(x, fp4=fp4) @ w1.T)
    gate, up = np.split(first, 2, axis=1)
    gate = np.minimum(gate, 10)
    # Bound only the exponential to avoid overflow on large negative gate values.
    activated = gate / (1 + np.exp(np.minimum(-gate, 80))) * np.clip(up, -10, 10)
    if weight is not None:
        activated *= weight[:, None]
    return reference.bf16(round_mx(activated, fp4=fp4) @ w2.T)


def expected_output(cfg, rank, bs, routing, selected):
    model, seed = cfg["model"], cfg["seed"]
    local = model["num_experts"] // EP
    fp4 = cfg["numerics"] == "deepgemm-a4w4"
    x, ids, weights = inputs(cfg, rank, bs, routing, world=EP)
    x, ids, weights = x[selected], ids[selected], weights[selected]
    result = np.zeros_like(x)
    for owner in np.unique(ids // local):
        raw = reference.make_weights(local, 64, 64, seed + int(owner))
        for expert in range(local):
            tok, slot = np.where(ids == owner * local + expert)
            if tok.size:
                w1, w2 = (reference.unpack_weight((w[expert], sf[expert])) for w, sf in raw)
                result[tok] += projection(x[tok], w1, w2, weights[tok, slot], fp4=fp4)
    if model["num_shared_experts"]:
        raw = reference.make_weights(1, 64, 64, seed + 100000, weight_bits=8)
        w1, w2 = (reference.unpack_weight(pair, weight_bits=8)[0] for pair in raw)
        result += projection(x, w1, w2)
    return reference.bf16(result)


@pytest.mark.parametrize("routed,shared", SCENARIOS.values(), ids=SCENARIOS.keys())
@pytest.mark.parametrize("experts", EXPERTS, ids=lambda n: f"E{n}")
@pytest.mark.parametrize("bs", BATCHES, ids=lambda n: f"BS{n}")
def test_flash_ep64_golden(experts, bs, routed, shared):
    cfg = load_config(config_path(experts, shared), numerics=f"deepgemm-{routed}")
    assert cfg["model"] == dict(
        hidden=5120, intermediate_hidden=2304, num_experts=experts, num_topk=6, num_shared_experts=shared
    )
    assert tuple(cfg["bs_values"]) == BATCHES
    assert cfg["shared_weight_bits"] == 8
    # The full-size JSON is also directly usable by the installed Golden CLI.
    cfg["model"].update(hidden=64, intermediate_hidden=64)
    spec = golden.contract(cfg, EP, bs, "fp8", "balanced", 3)
    assert spec["routed_mode"] == routed and spec["route_weight_before_quant"]
    assert spec["activation_clamp"] == 10
    ranks = [EP - 1, 0]
    generated = golden.generate(cfg, spec, ranks, workers=1, chunk_tokens=2)
    local = experts // EP
    base, extra = divmod(bs * 6, local)
    for rank in ranks:
        output, counts, selected = generated[rank]
        np.testing.assert_array_equal(selected, [0, (bs - 1) // 2, bs - 1])
        # All sources contribute to counts, even when only three outputs are sampled.
        np.testing.assert_array_equal(counts, base + (np.arange(local) < extra))
        np.testing.assert_array_equal(output, expected_output(cfg, rank, bs, "balanced", selected))


@pytest.mark.parametrize("routing", ["random", "skewed"])
@pytest.mark.parametrize("routed,shared", SCENARIOS.values(), ids=SCENARIOS.keys())
def test_full_tokens_with_hot_or_empty_experts(routing, routed, shared):
    cfg = load_config(config_path(EXPERTS[-1], shared), "8", numerics=f"deepgemm-{routed}")
    cfg["model"].update(hidden=64, intermediate_hidden=64)
    spec = golden.contract(cfg, EP, 8, "fp8", routing, 0)
    results = golden.generate(cfg, spec, [0, EP - 1], workers=2, chunk_tokens=3)
    for rank in (0, EP - 1):
        output, counts, selected = results[rank]
        np.testing.assert_array_equal(selected, np.arange(8))
        np.testing.assert_array_equal(output, expected_output(cfg, rank, 8, routing, selected))
        if routing == "skewed":
            expert_ids = rank * len(counts) + np.arange(len(counts))
            np.testing.assert_array_equal(counts, (expert_ids < 6) * EP * 8)


def test_shared_contribution_and_cache_isolation(monkeypatch, tmp_path):
    """Zero routed weights isolate the unweighted shared output on the same input."""

    def zero_routes(*args, **kwargs):
        x, ids, weights = inputs(*args, **kwargs)
        return x, ids, np.zeros_like(weights)

    monkeypatch.setattr(benchmark, "inputs", zero_routes)
    paths = set()
    expected_shared = {}
    for routed, shared in SCENARIOS.values():
        cfg = load_config(config_path(EXPERTS[0], shared), "1", numerics=f"deepgemm-{routed}")
        cfg["model"].update(hidden=64, intermediate_hidden=64)
        spec = golden.contract(cfg, EP, 1, "fp8", "balanced", 0)
        paths.add(golden.cache_path(tmp_path, spec, 0))
        result = golden.generate(cfg, spec, list(range(EP)), workers=2)
        if shared and not expected_shared:
            raw = reference.make_weights(1, 64, 64, cfg["seed"] + 100000, weight_bits=8)
            w1, w2 = (reference.unpack_weight(pair, weight_bits=8)[0] for pair in raw)
            # Match the Golden's batched matmul shape so the independent
            # projection uses the same reduction order at BF16 rounding ties.
            x = np.concatenate([inputs(cfg, rank, 1, world=EP)[0] for rank in range(EP)])
            shared_rows = projection(x, w1, w2)
            for rank in range(EP):
                expected_shared[rank] = shared_rows[rank : rank + 1]
                assert expected_shared[rank].any()
        assert set(result) == set(range(EP))
        for rank, (output, counts, _) in result.items():
            base, extra = divmod(6, EXPERTS[0] // EP)
            np.testing.assert_array_equal(counts, base + (np.arange(len(counts)) < extra))
            if shared:
                np.testing.assert_array_equal(output, expected_shared[rank])
            else:
                assert not output.any()
    assert len(paths) == len(SCENARIOS)


@pytest.mark.parametrize("width", [5120, 2304])
def test_flash_mxfp4_packing_and_shared_scales(width):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, width)).astype(np.float32)
    x *= np.repeat(np.exp2(np.arange(width // 32) % 16 - 8), 32)
    x[0] = 0
    x[1, :32] = np.resize([0.25, -0.75, 1.25, 1.75, 2.5, 3.5, 5, 7.25], 32)
    packed, scales = reference.quantize_deepgemm(x, fp4=True)
    assert packed.dtype == scales.dtype == np.uint8
    assert packed.shape == (4, width // 2) and scales.shape == (4, width // 32)
    assert not scales[0].any() and not packed[0].any()
    np.testing.assert_array_equal(packed[1, :4], [0xA0, 0x42, 0x64, 0x76])
    np.testing.assert_array_equal(reference.unpack_weight((packed, scales)), round_mx(x, fp4=True))
    fp8, shared_scales = reference.quantize_deepgemm(x)
    assert not np.array_equal(shared_scales, scales)
    np.testing.assert_array_equal(reference.dequantize_input(fp8, shared_scales), round_mx(x, fp4=False))


@pytest.mark.parametrize("rows", [1, 2, 8, 16, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025])
def test_routed_projection_boundaries(rows):
    rng = np.random.default_rng(rows)
    x = reference.bf16(rng.normal(size=(rows, 64)))
    raw = reference.make_weights(1, 64, 64, 91)
    w1, w2 = (reference.unpack_weight(w)[0] for w in raw)
    w1 *= 32  # Exercise the upper gate clamp and both up bounds.
    weights = np.resize(np.array([0.0, -0.37, 1.0, 0.15], np.float32), rows)
    actual = reference.expert_forward(
        reference.unpack_weight(reference.quantize_deepgemm(x, fp4=True)),
        w1,
        w2,
        route_weight=weights,
        route_weight_before_quant=True,
        routed_mode="a4w4",
        activation_clamp=10.0,
    )
    np.testing.assert_array_equal(actual, projection(x, w1, w2, weights, fp4=True))
    assert not actual[::4].any()


@pytest.mark.parametrize("experts", EXPERTS)
def test_alternating_bs_golden_cache(tmp_path, experts):
    cfg = load_config(config_path(experts))
    cfg["model"].update(hidden=64, intermediate_hidden=64)
    seen = {}
    for bs in (256, 257, 256, 32, 1024, 1025, 32):
        spec = golden.prepare(cfg, EP, bs, [0], tmp_path, input_kind="fp8", check_tokens=2, workers=1)
        y, counts, selected = golden.load(tmp_path, spec, 0)
        assert np.isfinite(y).all() and counts.sum() == bs * 6
        np.testing.assert_array_equal(selected, [0, bs - 1])
        if bs in seen:
            np.testing.assert_array_equal(y, seen[bs])
        seen[bs] = y
        a8 = golden.contract(dict(cfg, numerics="deepgemm-a8w4"), EP, bs, "fp8", "balanced", 2)
        assert not golden.cache_path(tmp_path, a8, 0).exists()


@pytest.mark.parametrize("mode", ["deepgemm-a4w4", "deepgemm-a8w4"])
def test_rms_cache_key_and_bf16_order(mode):
    config = dict(
        numerics=mode,
        seed=1234,
        model=dict(hidden=5120, intermediate_hidden=2304, num_shared_experts=1, num_experts=384, num_topk=6),
    )
    spec = golden.contract(config, 8, 32, "fp8", "balanced", 0)
    changed = golden.contract(dict(config, rms_eps=1e-6), 8, 32, "fp8", "balanced", 0)
    assert "rms_eps" not in spec and changed["rms_eps"] == 1e-6
    with pytest.raises(ValueError, match="epsilon"):
        benchmark.numerical_settings(dict(config, rms_eps=0.0))
    rng = np.random.default_rng(1234)
    combined = rng.normal(size=(3, 5120)).astype(np.float32)
    combined[0] = 0
    gamma = reference.rms_weight_data(5120, 1234)
    rounded = reference.bf16(combined)
    expected = reference.bf16(rounded * (1 / np.sqrt((rounded**2).mean(1, keepdims=True) + 1e-6)) * gamma)
    np.testing.assert_array_equal(reference.combine_rms_norm(combined, gamma, 1e-6), expected)
