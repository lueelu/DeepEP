# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Tensor contract tests against the installed extension, without collectives."""

import importlib

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def native():
    pytest.importorskip("torch_npu")
    from deep_ep._native import require_native

    require_native("AllToAll MatMul contract tests")
    importlib.import_module("deep_ep_experimental.ep_gmm_fused._C")
    return torch.ops.deep_ep_ep_gmm_fused


def inputs(quantized=False):
    dtype = torch.float8_e4m3fn if quantized else torch.bfloat16
    a = torch.empty(8 * 529, 256, dtype=dtype, device="meta")
    b = torch.empty(512, 2048, dtype=dtype, device="meta")
    if quantized:
        sa = torch.empty(8 * 529, 4, 2, dtype=torch.float8_e8m0fnu, device="meta")
        sb = torch.empty(512, 32, 2, dtype=torch.float8_e8m0fnu, device="meta")
        return a, b, sa, sb
    return a, b, None, None


@pytest.mark.parametrize("quantized", [False, True])
def test_meta_shape_and_out(native, quantized):
    args = inputs(quantized)
    result = native.alltoall_matmul(*args)
    assert result.shape == (529, 512) and result.dtype == torch.bfloat16
    assert native.alltoall_matmul_out(*args, result) is result
    with pytest.raises(RuntimeError, match="out"):
        native.alltoall_matmul_out(*args, result[:, :-1])


def test_input_contracts(native):
    a, b, _, _ = inputs()
    with pytest.raises(RuntimeError, match="same dtype"):
        native.alltoall_matmul(a, b.float())
    with pytest.raises(RuntimeError, match="partition|divisible"):
        native.alltoall_matmul(a, b[:, :-1].contiguous())
    with pytest.raises(RuntimeError, match="contiguous"):
        native.alltoall_matmul(a, torch.empty(2048, 512, device="meta", dtype=b.dtype).T)
    with pytest.raises(RuntimeError, match="forward"):
        native.alltoall_matmul(a.requires_grad_(), b)


def test_scales_are_required_and_checked(native):
    a, b, sa, sb = inputs(True)
    with pytest.raises(RuntimeError, match="both scale"):
        native.alltoall_matmul(a, b)
    with pytest.raises(RuntimeError, match="A scale shape"):
        native.alltoall_matmul(a, b, sa[:-1], sb)
    with pytest.raises(RuntimeError, match="E8M0"):
        native.alltoall_matmul(a, b, sa.float(), sb)


def test_window_layout_constraints(native):
    small = native._alltoall_matmul_workspace([529, 512, 2048, 8, 512, 4, 0])
    large = native._alltoall_matmul_workspace([300000, 512, 2048, 8, 512, 4, 0])
    assert small == large  # The communication ring capacity is independent of total M.
    for config in (
        [529, 512, 2048, 8, 17, 4, 0],
        [529, 512, 2048, 8, 512, 1, 0],
        [529, 512, 2049, 8, 512, 4, 0],
        [529, 513, 2048, 8, 512, 4, 0],
    ):
        with pytest.raises(RuntimeError):
            native._alltoall_matmul_workspace(config)


def test_public_function_is_not_shadowed_by_module():
    package = importlib.import_module("deep_ep_experimental.ep_gmm_fused")
    # Importing initialization first must not replace the function with a module.
    assert callable(package.init_shmem_group)
    assert callable(package.alltoall_matmul)


def test_meta_window_arguments(native):
    args = inputs()
    assert native.alltoall_matmul(*args, 256, 2).shape == (529, 512)
    with pytest.raises(RuntimeError, match="shape|window|slots"):
        native.alltoall_matmul(*args, 17, 4)
