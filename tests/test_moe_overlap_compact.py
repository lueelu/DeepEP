"""Compact transport preserves multi-expert token contributions and gradients."""

import importlib.util

import pytest

from benchmarks.moe_overlap.config import Config


if importlib.util.find_spec("torch"):
    from benchmarks.moe_overlap.adapters import DispatchContext, DeepEPAdapter


def test_compact_expert_grouping_aggregation_and_input_gradient():
    torch = pytest.importorskip("torch")

    adapter = object.__new__(DeepEPAdapter)
    adapter.v1 = False
    adapter.config = Config(api="v2_elastic", num_sms=0, experts=8, ep=4, do_expand=False)
    x = (torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10).requires_grad_()
    # Includes two distinct local experts, duplicate expert slots, and no local route.
    routes = torch.tensor([[1, 0], [0, -1], [1, 1], [-1, -1]])
    gates = torch.tensor([[0.2, 0.8], [0.3, 0.0], [0.4, 0.6], [0.0, 0.0]])
    dispatch_ctx = DispatchContext(None, recv_topk_idx=routes, recv_topk_weights=gates)
    expert_inputs, weights, counts = adapter.unpack_expert_inputs(x, dispatch_ctx)
    assert counts.tolist() == [2, 3]
    torch.testing.assert_close(expert_inputs, x[[0, 1, 0, 2, 2]])
    torch.testing.assert_close(weights, torch.tensor([0.8, 0.3, 0.2, 0.4, 0.6]))
    w = torch.stack((torch.eye(3) * 2, torch.eye(3) * 3))
    z = torch.cat((expert_inputs[:2] @ w[0], expert_inputs[2:] @ w[1])) * weights[:, None]
    actual = adapter.prepare_combine(z, dispatch_ctx)
    golden = torch.stack(
        [
            sum((x[row] @ w[int(expert)]) * gates[row, slot] for slot, expert in enumerate(ids) if expert >= 0)
            if (ids >= 0).any()
            else x[row] * 0
            for row, ids in enumerate(routes)
        ]
    )
    torch.testing.assert_close(actual, golden)
    dx = torch.autograd.grad(actual.square().sum(), x, retain_graph=True)[0]
    reference_dx = torch.autograd.grad(golden.square().sum(), x)[0]
    torch.testing.assert_close(dx, reference_dx)
    dy = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    torch.testing.assert_close(adapter.pack_gradient(dy, dispatch_ctx), dy[[0, 1, 0, 2, 2]])


def test_empty_compact_receive_keeps_valid_expert_counts():
    torch = pytest.importorskip("torch")

    adapter = object.__new__(DeepEPAdapter)
    adapter.v1 = False
    adapter.config = Config(api="v2_elastic", num_sms=0, experts=8, do_expand=False)
    dispatch_ctx = DispatchContext(
        None, recv_topk_idx=torch.empty((0, 2), dtype=torch.int64), recv_topk_weights=torch.empty((0, 2))
    )
    expert_inputs, weights, counts = adapter.unpack_expert_inputs(torch.empty((0, 3)), dispatch_ctx)
    assert expert_inputs.shape == (0, 3) and weights.numel() == 0
    assert counts.tolist() == [0, 0]
    assert adapter.prepare_combine(expert_inputs, dispatch_ctx).shape == (0, 3)


def test_compact_bf16_contributions_accumulate_in_fp32():
    torch = pytest.importorskip("torch")

    adapter = object.__new__(DeepEPAdapter)
    adapter.v1 = False
    adapter.config = Config(api="v2_elastic", do_expand=False)
    dispatch_ctx = DispatchContext(None, token_rows=torch.tensor([0, 1, 0, 0]), received_rows=3)
    values = torch.tensor([[256], [-2], [1], [-256]], dtype=torch.bfloat16)
    expected = torch.tensor([[1], [-2], [0]], dtype=torch.bfloat16)
    torch.testing.assert_close(adapter.prepare_combine(values, dispatch_ctx), expected, rtol=0, atol=0)


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_expand_switch_requires_boolean(value):
    with pytest.raises(ValueError, match="do_expand must be boolean"):
        Config(api="v2_elastic", num_sms=0, do_expand=value).validate()


def test_compact_switch_is_explicitly_v2():
    with pytest.raises(ValueError, match="requires V2"):
        Config(do_expand=False).validate()
