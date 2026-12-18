# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import sys

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api
from api_test_support import DTYPES, Tensor, quantized_backend as quantized_backend, weights


@pytest.mark.parametrize("bf16", [False, True])
def test_public_workflow_output_stats_timer_and_preparation_reuse(backend, bf16):
    b = backend.buffer
    assert b.x.shape == (17, 1024) and b.x_sf.shape == (17, 32)
    original = b.x
    assert b.allocate_inputs() is b and b.x is original
    x = Tensor(np.ones((17, 1024)), "bfloat16") if bf16 else None
    b.validate_inputs(17, x=x)
    b.prepare(17)
    b.prepare(17)
    y, stats = Tensor(np.zeros((17, 1024)), "bfloat16"), Tensor([7, 11], "int32")
    assert api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=stats, x=x) is None
    np.testing.assert_array_equal(y.data, 3)
    np.testing.assert_array_equal(stats.data, [9, 14])
    timer = b.allocate_timer()
    assert not timer.data.any()
    api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=stats, x=x, timer=timer)
    np.testing.assert_array_equal(stats.data, [11, 17])
    launches = [event[1] for event in backend.events if isinstance(event, tuple) and event[0] == "launch"]
    assert launches[0][8] is None and launches[1][8] is timer
    assert (launches[0][1] is None) == bf16
    assert launches[0][-1] is y and launches[1][-1] is y
    assert (
        sum(event == ("prepare", 17) for event in backend.events if isinstance(event, tuple) and event[0] == "prepare")
        == 1
    )
    assert stats.streams == [b._runtime.stream, b._runtime.stream]
    assert b.workspace_bytes == 4096 and b.symmetric_buffer_bytes == 2 << 20
    b.prepare(1)
    assert b._plan.bs == 1 and b._plan_bs == 1


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_fp4_and_packed_e8m0_are_reinterpreted_without_numeric_cast(backend, dtype):
    raw = np.arange(512 * 64, dtype=np.uint8).reshape(1, 512, 64)
    # Distinct row-dependent bytes expose both weight and scale column mismatches.
    row_ids = np.arange(512, dtype=np.uint16)
    raw[0, :, 0] = row_ids % 256
    raw[0, :, 1] = row_ids // 256
    sf = np.empty((1, 512, 4), dtype=np.uint8)
    sf[0, :, 0] = row_ids % 256
    sf[0, :, 1] = row_ids // 256
    sf[0, :, 2:] = np.array([129, 140], dtype=np.uint8)
    pair = Tensor(raw.view(DTYPES[dtype]), dtype), Tensor(sf.view(np.int32), "int32")
    order = np.array([*range(128), *range(256, 384), *range(128, 256), *range(384, 512)])
    prepared = api.transform_weights_for_mega_moe(pair, pair, layout="legacy", keep_planar=True)
    for idx, (weight, scale) in enumerate(prepared):
        rows = order if idx == 0 else np.arange(512)
        np.testing.assert_array_equal(weight.data, raw[:, rows])
        np.testing.assert_array_equal(scale.data, sf[:, rows].reshape(1, 512, 2, 2))
        assert weight.dtype == "uint8" and scale.dtype == "float8_e8m0fnu"
        assert weight.npu_format == 50
    assert sum(isinstance(event, tuple) and event[0] == "format_cast" for event in backend.events) == 3
    planar_weight, planar_scale = prepared[0].select(False)
    np.testing.assert_array_equal(planar_weight.data, raw)
    np.testing.assert_array_equal(planar_scale.data, sf.reshape(1, 512, 2, 2))


def test_shared_fp4_preparation_retains_planar_weights_and_scales(backend):
    raw = np.arange(512 * 64, dtype=np.uint8).reshape(1, 512, 64)
    sf = np.arange(512 * 4, dtype=np.uint8).reshape(1, 512, 2, 2)
    pair = Tensor(raw, "uint8"), Tensor(sf, "float8_e8m0fnu")
    for weight, scale in api.transform_weights_for_mega_moe(pair, pair, shared=True):
        np.testing.assert_array_equal(weight.data, raw)
        np.testing.assert_array_equal(scale.data, sf)


@pytest.mark.parametrize("dtype", ["uint8", "float8_e4m3fn"])
def test_shared_weight_formats_keep_routed_fp4_and_launch(backend, dtype):
    b = backend.buffer
    b.num_shared_experts = 1
    inputs = []
    for n, k in ((2 * b.intermediate_hidden, b.hidden), (b.hidden, b.intermediate_hidden)):
        width = k // 2 if dtype == "uint8" else k
        raw = np.broadcast_to(np.arange(n, dtype=np.uint8)[None, :, None], (1, n, width)).copy()
        inputs.append((Tensor(raw, dtype), Tensor(np.full((1, n, k // 64, 2), 127), "float8_e8m0fnu")))
    shared_w1, shared_w2 = api.transform_weights_for_mega_moe(*inputs, shared=True)
    y = Tensor(np.zeros((17, b.hidden)), "bfloat16")
    api.fp8_fp4_mega_moe(y, *weights(), b, shared_l1_weights=shared_w1, shared_l2_weights=shared_w2)
    launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
    assert launch[4].dtype == "uint8"
    for prepared, raw in zip((shared_w1, shared_w2), inputs, strict=True):
        assert prepared[0].npu_format == (50 if dtype == "uint8" else 51)
        np.testing.assert_array_equal(prepared[0].data, raw[0].data)
        np.testing.assert_array_equal(prepared[1].data, raw[1].data)
    assert launch[9] is shared_w1[0] and launch[10] is shared_w2[0]

    if dtype == "float8_e4m3fn":
        shared_w2[0].npu_format = 50
        with pytest.raises(ValueError, match="FP8 weights require NZ"):
            api.fp8_fp4_mega_moe(y, *weights(), b, shared_l1_weights=shared_w1, shared_l2_weights=shared_w2)


@pytest.mark.parametrize("keep_planar", [True, False])
@pytest.mark.parametrize("capacity_fallback", [False, True])
def test_default_routed_weights_can_use_legacy_layout(backend, monkeypatch, keep_planar, capacity_fallback):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    monkeypatch.setattr(sys.modules["torch"], "Tensor", Tensor, raising=False)
    monkeypatch.setattr(sys.modules["torch"], "int16", "int16", raising=False)
    monkeypatch.setattr(backend.ext.Plan, "optimized_available", not capacity_fallback, raising=False)
    b = backend.buffer
    b.num_shared_experts = 1
    b.num_max_tokens_per_rank = 257
    b.x = Tensor(np.zeros((257, b.hidden)), "float8_e4m3fn")
    b.x_sf = Tensor(np.ones((257, b.hidden // 32)), "float8_e8m0fnu")
    b.topk_idx = Tensor(np.tile([0, 1], (257, 1)), "int32")
    b.topk_weights = Tensor(np.tile([0.4, 0.6], (257, 1)), "float32")
    torch_npu = sys.modules["torch_npu"]
    format_cast = torch_npu.npu_format_cast
    to_nd = []

    def cast_with_inverse(tensor, acl_format, **kwargs):
        if acl_format == 2:
            assert tensor.npu_format == 50 and tensor.dtype == "uint8"
            to_nd.append(tensor)
            return Tensor(tensor.data.copy(), tensor.dtype, tensor.device)
        return format_cast(tensor, acl_format, **kwargs)

    monkeypatch.setattr(torch_npu, "npu_format_cast", cast_with_inverse)
    synchronizations = []
    monkeypatch.setattr(b._runtime.stream, "synchronize", lambda: synchronizations.append(True), raising=False)
    rng = np.random.default_rng(12345)
    routed = weights()
    for weight, scale in routed:
        weight.npu_format = 2
        weight.data[:] = rng.integers(0, 256, weight.shape, dtype=np.uint8)
        scale.data[:] = rng.integers(0, 255, scale.shape, dtype=np.uint8)
    shared_raw = tuple(
        (Tensor(weight.data[:1].copy(), "uint8"), Tensor(scale.data[:1].copy(), "float8_e8m0fnu"))
        for weight, scale in routed
    )
    if capacity_fallback:
        # At the SHMEM limit the plan only has a legacy layout, even with FP8 shared weights.
        shared_raw = tuple(
            (
                Tensor(np.zeros((1, n, k), np.uint8), "float8_e4m3fn"),
                Tensor(np.full((1, n, k // 64, 2), 127, np.uint8), "float8_e8m0fnu"),
            )
            for n, k in ((512, 1024), (1024, 256))
        )
    options = {} if keep_planar else {"keep_planar": False}
    w1, w2 = api.transform_weights_for_mega_moe(*routed, **options)
    shared_w1, shared_w2 = api.transform_weights_for_mega_moe(*shared_raw, shared=True)

    capturing = True
    monkeypatch.setattr(b, "_stream_is_capturing", lambda: capturing)
    y = Tensor(np.zeros((256, b.hidden)), "bfloat16")
    with pytest.raises(RuntimeError, match="before graph capture"):
        api.fp8_fp4_mega_moe(y, w1, w2, b, shared_l1_weights=shared_w1, shared_l2_weights=shared_w2)
    assert not to_nd

    for bs, capturing, expected_preparations in ((256, False, 2), (257, False, 3), (256, True, 3), (257, True, 3)):
        y = Tensor(np.zeros((bs, b.hidden)), "bfloat16")
        api.fp8_fp4_mega_moe(y, w1, w2, b, shared_l1_weights=shared_w1, shared_l2_weights=shared_w2)
        assert len(to_nd) == len(synchronizations) == expected_preparations
        launch = [event[1] for event in backend.events if isinstance(event, tuple) and event[0] == "launch"][-1]
        rows = np.array([*range(128), *range(256, 384), *range(128, 256), *range(384, 512)])
        if bs > 256:
            rows = np.arange(512)
        np.testing.assert_array_equal(launch[4].data, routed[0][0].data[:, rows])
        np.testing.assert_array_equal(launch[5].data, routed[1][0].data)
        np.testing.assert_array_equal(launch[6].data, routed[0][1].data[:, rows])
        np.testing.assert_array_equal(launch[7].data, routed[1][1].data)
        assert launch[9] is shared_w1[0] and launch[10] is shared_w2[0]

    w1[0].add_(Tensor(np.ones(w1[0].shape), "uint8"))
    with pytest.raises(ValueError, match="modified in-place"):
        api.fp8_fp4_mega_moe(y, w1, w2, b, shared_l1_weights=shared_w1, shared_l2_weights=shared_w2)
    assert len(to_nd) == len(synchronizations) == 3


def test_explicit_tiled_weights_reject_fp4_shared(backend, monkeypatch):
    monkeypatch.setattr(backend.ext.Plan, "optimized_available", True, raising=False)
    b = backend.buffer
    b.num_shared_experts = 1
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    shared_raw = tuple(
        (Tensor(weight.data[:1].copy(), "uint8"), Tensor(scale.data[:1].copy(), "float8_e8m0fnu"))
        for weight, scale in raw
    )
    w1, w2 = api.transform_weights_for_mega_moe(*raw, layout="tiled", keep_planar=False)
    shared_w1, shared_w2 = api.transform_weights_for_mega_moe(*shared_raw, shared=True)
    y = Tensor(np.zeros((17, b.hidden)), "bfloat16")
    with pytest.raises(ValueError, match='layout="legacy"'):
        api.fp8_fp4_mega_moe(y, w1, w2, b, shared_l1_weights=shared_w1, shared_l2_weights=shared_w2)


def test_fp4_untile_preserves_nonperiodic_bytes_with_a_k_tail(backend):
    rng = np.random.default_rng(23456)
    weight = Tensor(rng.integers(0, 256, (2, 768, 640), dtype=np.uint8), "uint8")
    round_trip = api._untile_fp4_weight(api._tilepack_fp4_for_nz_cast(weight))
    np.testing.assert_array_equal(round_trip.data, weight.data)


def test_mixed_shared_weight_formats_are_rejected_before_launch(backend):
    b = backend.buffer
    b.num_shared_experts = 1
    w1 = Tensor(np.zeros((1, 512, 512)), "uint8")
    w2 = Tensor(np.zeros((1, 1024, 256)), "float8_e4m3fn")
    w1.npu_format, w2.npu_format = 50, 51
    scale1 = Tensor(np.full((1, 512, 16, 2), 127), "float8_e8m0fnu")
    scale2 = Tensor(np.full((1, 1024, 4, 2), 127), "float8_e8m0fnu")
    with pytest.raises(TypeError, match="same dtype"):
        api.fp8_fp4_mega_moe(
            Tensor(np.zeros((17, b.hidden)), "bfloat16"),
            *weights(),
            b,
            shared_l1_weights=(w1, scale1),
            shared_l2_weights=(w2, scale2),
        )
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


@pytest.mark.parametrize("bf16", [False, True])
def test_routed_layout_switches_with_actual_bs_without_hot_path_cast(backend, bf16):
    b = backend.buffer
    b.num_max_tokens_per_rank = 4096
    b.x = Tensor(np.zeros((4096, 1024)), "float8_e4m3fn")
    b.x_sf = Tensor(np.zeros((4096, 32)), "float8_e8m0fnu")
    b.topk_idx = Tensor(np.tile([0, 1], (4096, 1)), "int32")
    b.topk_weights = Tensor(np.ones((4096, 2)), "float32")
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    raw[0][0].data[:, :, 0] = np.arange(512, dtype=np.uint16) % 251
    w1, w2 = api.transform_weights_for_mega_moe(*raw, layout="legacy", keep_planar=True)
    # Preparing weights must not share writable storage with the caller's raw scales.
    assert w1.select(False)[1].untyped_storage().data_ptr() != raw[0][1].untyped_storage().data_ptr()
    casts = sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events)
    for bs in (96, 256, 257, 4096, 96):
        output = Tensor(np.zeros((bs, 1024)), "bfloat16")
        x = Tensor(np.ones((bs, 1024)), "bfloat16") if bf16 else None
        api.fp8_fp4_mega_moe(output, w1, w2, b, x=x)
        launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
        selected = w1.select(bs <= 256)
        assert launch[4] is selected[0] and launch[6] is selected[1]
        assert b._plan.bs == bs  # actual BS, not max capacity or per-expert M
    assert sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events) == casts
    with pytest.raises(ValueError, match="keep its returned l1 pair intact"):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((257, 1024)), "bfloat16"), tuple(w1), w2, b)


@pytest.mark.parametrize("override", [None, "auto", "urma", "mte"])
@pytest.mark.parametrize("keep_planar", [False, True])
def test_auto_fp4_preparation_respects_backend_override(backend, monkeypatch, override, keep_planar):
    # Exercise the tensor path used with torch installed, including the extra NZ casts.
    monkeypatch.setattr(sys.modules["torch"], "Tensor", Tensor, raising=False)
    if override is None:
        monkeypatch.delenv("DEEPEP_MEGAMOE_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", override)
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    w1, w2 = api.transform_weights_for_mega_moe(*raw, keep_planar=keep_planar)
    assert w1.tiled and w2.tiled
    eager = override != "mte"
    assert (w1._legacy_layouts is not None) == eager
    assert (w2._legacy_layouts is not None) == eager
    casts = sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events)
    assert casts == (2 + int(keep_planar)) * (2 if eager else 1)


@pytest.mark.parametrize(("options", "gmm1_tensors", "casts"), [({}, 4, 3), ({"keep_planar": False}, 2, 2)])
def test_optimized_launch_uses_both_tiled_weight_pairs(backend, monkeypatch, options, gmm1_tensors, casts):
    plan = backend.ext.Plan
    original_forward = plan.forward
    calls = []

    def forward_with_optimized_flag(self, *args):
        calls.append(args)
        return original_forward(self, *args[:-2])

    monkeypatch.setattr(plan, "optimized_available", True, raising=False)
    monkeypatch.setattr(plan, "forward", forward_with_optimized_flag)
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    w1, w2 = api.transform_weights_for_mega_moe(*raw, **options)
    output = Tensor(np.zeros((17, 1024)), "bfloat16")

    api.fp8_fp4_mega_moe(output, w1, w2, backend.buffer)

    assert calls[-1][4:8] == (w1[0], w2[0], w1[1], w2[1])
    assert calls[-1][-2:] == (True, None)
    assert len(w1.tensors()) == gmm1_tensors
    assert len(w2.tensors()) == 2
    assert w1._legacy_layouts is None and w2._legacy_layouts is None
    assert sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events) == casts


@pytest.mark.parametrize("layout", [True, False])
@pytest.mark.parametrize("index", [0, 1])
def test_prepared_layout_mutation_is_not_silently_cached(backend, layout, index):
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    w1, _ = api.transform_weights_for_mega_moe(*raw, layout="legacy", keep_planar=True)
    tensor = w1.select(layout)[index]
    tensor.add_(Tensor(np.ones(tensor.shape), tensor.dtype))
    # Even requesting the other layout must fail rather than using an out-of-date copy.
    with pytest.raises(ValueError, match="modified in-place"):
        w1.select(not layout)


def test_fp4_transform_rejects_double_preparation(backend):
    pair = Tensor(np.zeros((1, 256, 64)), "uint8"), Tensor(np.ones((1, 256, 2, 2)), "float8_e8m0fnu")
    pair[0].npu_format = 50
    with pytest.raises(ValueError, match="already converted NZ"):
        api.transform_weights_for_mega_moe(pair, pair)


def test_routed_transform_rejects_incomplete_gate_up_pair(backend):
    pair = Tensor(np.zeros((1, 128, 64)), "uint8"), Tensor(np.ones((1, 128, 2, 2)), "float8_e8m0fnu")
    with pytest.raises(ValueError, match="divisible by 128"):
        api.transform_weights_for_mega_moe(pair, pair)


@pytest.mark.parametrize("weight_format", [29, 50])
def test_prepared_fp4_nz_variants_reach_launch(backend, weight_format):
    w1, w2 = weights()
    w1[0].npu_format = w2[0].npu_format = weight_format
    api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), w1, w2, backend.buffer)
    assert any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


@pytest.mark.parametrize("name", ["l1_weights", "l2_weights", "shared_l1_weights", "shared_l2_weights"])
@pytest.mark.parametrize("weight_format", [2, 4, 51, 52, 53, 54])
def test_invalid_fp4_layout_rejected_with_tensor_context_before_launch(backend, name, weight_format):
    b = backend.buffer
    b.num_shared_experts = 2
    pairs = dict(zip(("l1_weights", "l2_weights", "shared_l1_weights", "shared_l2_weights"), (*weights(), *weights())))
    pairs[name][0].npu_format = weight_format
    with pytest.raises(ValueError, match=rf"{name}:.*got format={weight_format}, dtype=uint8, shape="):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), sym_buffer=b, **pairs)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


def test_format_cast_returning_nd_fails_at_preparation(backend, monkeypatch):
    monkeypatch.setattr(sys.modules["torch_npu"], "npu_format_cast", lambda t, *a, **k: t)
    pair = (Tensor(np.zeros((1, 256, 64)), "uint8"), Tensor(np.full((1, 256, 2, 2), 127), "float8_e8m0fnu"))
    with pytest.raises(ValueError, match="l1_weights:.*got format=2"):
        api.transform_weights_for_mega_moe(pair, pair)
