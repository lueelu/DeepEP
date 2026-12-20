"""Check MegaMHC storage aliasing, shifted mixes and both MX formats on CPU."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api, mhc, reference


@pytest.fixture(scope="module")
def torch():
    module = pytest.importorskip("torch")
    if not hasattr(module, "float8_e8m0fnu"):
        pytest.skip("MegaMoE activation buffers require torch.float8_e8m0fnu")
    return module


def buffer(torch, *, a4=True, hidden=5120, capacity=5, device="cpu"):
    # Use the actual allocator and wrapper, without bootstrapping a SHMEM group.
    b = api.SymmBuffer.__new__(api.SymmBuffer)
    b._runtime = SimpleNamespace(ensure_alive=lambda: None, closed=True)
    b._device = torch.device(device)
    b.mma_type = "fp4xfp4" if a4 else "fp8xfp4"
    b.num_max_tokens_per_rank, b.hidden, b.num_topk = capacity, hidden, 6
    b.x = None
    return b.allocate_inputs()


def check_quantized(torch, b, source):
    rows = len(source)

    def raw(tensor):
        return tensor[:rows].view(torch.uint8).cpu().numpy()

    y = source.float().cpu().numpy()
    data, sf = reference.quantize_deepgemm(y)
    np.testing.assert_array_equal(raw(b.x_sf), sf)
    np.testing.assert_array_equal(raw(b.x), data)
    if b.x_fp4 is not None:
        data, sf = reference.quantize_deepgemm(y, fp4=True)
        np.testing.assert_array_equal(raw(b.x_fp4_sf), sf)
        actual = raw(b.x_fp4)
        if source.device.type == "npu":
            # Either zero sign is valid in the native MXFP4 operator.
            np.testing.assert_array_equal(reference.unpack_weight((actual, sf)), reference.unpack_weight((data, sf)))
        else:
            np.testing.assert_array_equal(actual, data)


@pytest.mark.parametrize("a4", [False, True])
def test_views_alias_real_buffer_and_preserve_tail(torch, a4):
    b = buffer(torch, a4=a4)
    rows = 3
    outputs = b.mhc_outputs(rows)
    assert set(outputs) == {"y_fp8", "y_fp8_routed_sf", "y_fp4", "y_routed_sf"}
    for name, dst, width, dtype in (
        ("y_fp8", b.x, 5120, torch.float8_e4m3fn),
        ("y_fp8_routed_sf", b.x_sf, 80, torch.int16),
        ("y_fp4", b.x_fp4, 2560, torch.int8),
        ("y_routed_sf", b.x_fp4_sf, 80, torch.int16),
    ):
        view = outputs[name]
        if dst is None:
            assert view is None and not a4
            continue
        assert view.shape == (rows, width) and view.dtype == dtype
        assert view.is_contiguous() and view.data_ptr() == dst.data_ptr()
        dst.view(torch.uint8).fill_(17)
        view.view(torch.uint8).fill_(19)
        assert (dst[:rows].view(torch.uint8) == 19).all()
        assert (dst[rows:].view(torch.uint8) == 17).all()
    empty = mhc.mhc_outputs(b, 0, use_a4=a4)
    assert all(value is None or not value.numel() for value in empty.values())
    with pytest.raises(ValueError, match="use_a4"):
        mhc.mhc_outputs(b, rows, use_a4=not a4)
    for invalid in (-1, 6, True, 3.0):
        with pytest.raises(ValueError, match="num_tokens"):
            mhc.mhc_outputs(b, invalid)


def test_invalid_buffer_and_aliases_fail_before_writes(torch):
    b = buffer(torch)
    with pytest.raises(ValueError, match="y_bf16"):
        mhc.quantize_mhc_input(b, torch.zeros(2, b.hidden))
    with pytest.raises(ValueError, match="y_bf16"):
        mhc.quantize_mhc_input(b, torch.zeros(2, 4096, dtype=torch.bfloat16))
    b.x_fp4_sf = b.x_sf
    with pytest.raises(ValueError, match="overlap"):
        mhc.mhc_outputs(b, 2)
    b.x_fp4_sf = torch.empty(5, 320, dtype=torch.float8_e8m0fnu)[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        mhc.mhc_outputs(b, 2)

    def destroyed():
        raise RuntimeError("destroyed")

    b._runtime.ensure_alive = destroyed
    with pytest.raises(RuntimeError, match="destroyed"):
        mhc.mhc_outputs(b, 2)


def activations(torch):
    x = torch.randn((3, 5120), generator=torch.Generator().manual_seed(2304)).bfloat16()
    x[0].zero_()
    x[1, :32] = 1e-6
    x[1, 32:64] = 448
    x[1, 64:96] = 450
    x[2, :32] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.25] * 4)
    x[2, 32:64] = -x[2, :32]
    return x


@pytest.mark.parametrize("a4", [True, False])
def test_quantize_normalized_bf16_directly_into_destinations(torch, a4):
    b = buffer(torch, a4=a4)
    x = activations(torch)
    before = x.clone()
    assert mhc.quantize_mhc_input(b, x) is None
    assert torch.equal(x, before)
    check_quantized(torch, b, x)
    assert mhc.quantize_mhc_input(b, x[:0]) is None
    check_quantized(torch, b, x)
    if a4:
        assert not torch.equal(b.x_sf[:3].view(torch.uint8), b.x_fp4_sf[:3].view(torch.uint8))


def make_inputs(torch, rows=3, hidden=1024):
    rng = torch.Generator().manual_seed(81)

    def values(*shape):
        return torch.randint(-7, 8, shape, generator=rng).float() / 8

    args = dict(
        x=values(rows, hidden).bfloat16(),
        residual=values(rows, 4, hidden).bfloat16(),
        post_mix=values(rows, 4, 1),
        comb_res_mix=values(rows, 4, 4),
        shifted_prev_mix=values(rows, 4, 1),
        fn=values(24, 4 * hidden) / 32,
        mix_scales=values(3),
        mix_bases=values(24),
        rmsnorm_weight=(values(hidden) + 1).bfloat16(),
        hc_mult=4,
        hc_norm_eps=2e-5,
        hc_pre_eps=3e-4,
        hc_post_scale=1.25,
        sinkhorn_eps=2e-6,
        num_sinkhorn_iters=5,
        rmsnorm_eps=7e-6,
        rmsnorm_scale=1.25,
    )
    next_state = dict(
        new_residual=torch.empty_like(args["residual"]),
        new_prev_mix=torch.empty_like(args["shifted_prev_mix"]),
        new_post_mix=torch.empty_like(args["post_mix"]),
        new_comb_res_mix=torch.empty_like(args["comb_res_mix"]),
    )
    return args, next_state


def test_shifted_mhc_and_dual_quantization_against_numpy(torch):
    args, state = make_inputs(torch)
    b = buffer(torch, hidden=1024)
    originals = {key: t.float().numpy().copy() for key, t in args.items() if isinstance(t, torch.Tensor)}
    y = torch.empty_like(args["x"])
    assert mhc.mega_mhc(**args, **state, y_bf16=y, **b.mhc_outputs(len(y))) is None
    for key, before in originals.items():
        np.testing.assert_array_equal(args[key].float().numpy(), before)
    # Independent CPU equations. Non-symmetric mixing exposes a transpose
    # error, and the incoming pre-mix differs from the newly projected one.
    v = originals
    updated = v["x"][:, None] * v["post_mix"] + np.einsum("tij,tih->tjh", v["comb_res_mix"], v["residual"])
    updated = reference.bf16(updated)
    np.testing.assert_array_equal(state["new_residual"].float().numpy(), updated)
    scale = np.sqrt(np.mean(updated**2, axis=(1, 2)) + args["hc_norm_eps"])
    logits = updated.reshape(3, -1) @ v["fn"].T / scale[:, None]
    logits = logits * np.repeat(v["mix_scales"], [4, 4, 16]) + v["mix_bases"]
    mix = 1 / (1 + np.exp(-logits[:, :8]))
    np.testing.assert_allclose(state["new_prev_mix"][:, :, 0], mix[:, :4] + args["hc_pre_eps"], rtol=1e-5)
    np.testing.assert_allclose(state["new_post_mix"][:, :, 0], mix[:, 4:] * args["hc_post_scale"], rtol=1e-5)
    matrix = np.exp(logits[:, 8:].reshape(-1, 4, 4))
    eps = args["sinkhorn_eps"]
    matrix = matrix / matrix.sum(2, keepdims=True) + eps
    for step in range(args["num_sinkhorn_iters"]):
        if step:
            matrix /= matrix.sum(2, keepdims=True) + eps
        matrix /= matrix.sum(1, keepdims=True) + eps
    np.testing.assert_allclose(state["new_comb_res_mix"], matrix, rtol=1e-5)
    norm = reference.bf16((updated * v["shifted_prev_mix"]).sum(1))
    norm /= np.sqrt((norm**2).mean(1, keepdims=True) + args["rmsnorm_eps"])
    expected = reference.bf16(norm * v["rmsnorm_weight"] * args["rmsnorm_scale"])
    np.testing.assert_array_equal(y.float().numpy(), expected)
    check_quantized(torch, b, y)


def test_optional_outputs_empty_inputs_and_validation(torch):
    args, state = make_inputs(torch)
    b = buffer(torch, hidden=1024)
    outputs = mhc.mhc_outputs(b, 3)
    mhc.mega_mhc(**args, **state, **outputs)
    for key, scale in (("y_fp4", "y_routed_sf"), ("y_fp8", "y_fp8_routed_sf")):
        column = torch.empty_strided((3, 16), (1, 4), dtype=torch.int16)
        # y_gemm_sf is also accepted for historical FP8-only calls.
        data = torch.empty_like(outputs[key])
        mhc.mega_mhc(**args, **state, **{key: data}, y_gemm_sf=column)
        assert torch.equal(column, outputs[scale])
        assert torch.equal(data.view(torch.uint8), outputs[key].view(torch.uint8))
    for change, message in (
        (dict(hc_mult=3), "hc_mult"),
        (dict(num_sinkhorn_iters=0), "num_sinkhorn_iters"),
        (dict(y_routed_sf=None), "matching scale"),
        (dict(y_fp8_gemm_sf=outputs["y_fp8_routed_sf"]), "matching scale"),
        (dict(y_fp8_routed_sf=outputs["y_routed_sf"]), "overlap"),
        (dict(new_residual=args["residual"]), "overlap"),
        (dict(y_fp4=outputs["y_fp4"].view(torch.uint8)), "y_fp4"),
    ):
        with pytest.raises(ValueError, match=message):
            mhc.mega_mhc(**{**args, **state, **outputs, **change})
    empty, empty_state = make_inputs(torch, rows=0)
    assert mhc.mega_mhc(**empty, **empty_state, **mhc.mhc_outputs(b, 0)) is None


@pytest.mark.skipif(os.getenv("DEEPEP_RUN_NPU_MHC_TEST") != "1", reason="Requires one explicitly selected Ascend NPU")
def test_native_fp4_and_torch_fp8_against_cpu(torch):
    import torch_npu  # noqa: F401

    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    b = buffer(torch, device="npu:0")
    x = activations(torch).npu()
    mhc.quantize_mhc_input(b, x)
    check_quantized(torch, b, x)
    args, state = make_inputs(torch, hidden=b.hidden)
    cpu_y = torch.empty_like(args["x"])
    mhc.mega_mhc(**args, **state, y_bf16=cpu_y)
    device_inputs = {k: v.npu() if isinstance(v, torch.Tensor) else v for k, v in args.items()}
    device_state = {k: torch.empty_like(v, device="npu") for k, v in state.items()}
    y = torch.empty_like(x)
    mhc.mega_mhc(**device_inputs, **device_state, y_bf16=y, **b.mhc_outputs(len(y)))
    for key, value in device_state.items():
        torch.testing.assert_close(value.cpu(), state[key], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(y.cpu(), cpu_y, rtol=0.008, atol=1e-5)
    check_quantized(torch, b, y)
