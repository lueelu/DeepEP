# Copyright (c) 2026, Lu Lu
# Modified by guofanfeng 2026

"""Two-rank real-device lifetime/stream/queued-forward regression.

Launch with torchrun --nproc-per-node=2 after installing the training wheel.
This compares repeated calls and gradients, not an independent golden.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import SymmBuffer, bf16_mega_moe


def expect_error(action, message):
    try:
        action()
    except (RuntimeError, ValueError) as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"Expected rejection: {message}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-iterations", type=int, default=0, help="Additional sequential reuse iterations")
    args = parser.parse_args()
    if args.stress_iterations < 0:
        parser.error("--stress-iterations must be nonnegative")
    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    group = dist.group.WORLD
    size = dist.get_world_size()
    torch.manual_seed(20260825)
    device = f"npu:{torch.npu.current_device()}"
    m, h, f, e, topk = 129, 256, 512, 3, 4
    ids = (torch.arange(m * topk, dtype=torch.int32).reshape(m, topk) % (size * e)).to(device)
    # Use the same expert weights throughout the sequential and queued runs.
    w1 = (torch.randn(e, 2 * f, h) * 0.02).to(device=device, dtype=torch.bfloat16)
    w2 = (torch.randn(e, h, f) * 0.02).to(device=device, dtype=torch.bfloat16)
    modes = [
        (mode, limit, dtype)
        for mode, limit in (("bf16", 0.0), ("none", 0.05), ("mxfp8", 0.05))
        for dtype in (torch.bfloat16, torch.float32)
    ]

    # The first two microbatches share a plan but carry different data.
    modes.insert(1, modes[0])
    generator = torch.Generator().manual_seed(20260825 + rank)
    batches = []
    for index, (_, _, dtype) in enumerate(modes):
        x = (torch.randn(m, h, generator=generator) * 0.1).to(device=device, dtype=torch.bfloat16)
        dy = (torch.randn(m, h, generator=generator) * 0.1).to(device=device, dtype=torch.bfloat16)
        p = torch.rand(m, topk, generator=generator).softmax(dim=-1).to(device=device, dtype=dtype)
        batches.append((x, ids.roll(index, dims=1), p, dy))

    def forward(op, index=0, *, legacy_layout=False, routes_override=None, weights_override=None):
        x, routes, weights, _ = batches[index]
        if routes_override is not None:
            routes = routes_override
        if weights_override is not None:
            weights = weights_override
        mode, limit, _ = modes[index]
        w1_in, w2_in = w1, w2
        if legacy_layout:
            w1_in, w2_in = (w.transpose(1, 2).contiguous() for w in (w1, w2))
        values = [v.detach().clone().requires_grad_() for v in (x, weights, w1_in, w2_in)]
        x, weights, w1_in, w2_in = values
        op.x, op.topk_idx, op.topk_weights = x, routes, weights
        op.gmm1_save_type = mode
        y = torch.empty_like(x, requires_grad=False)
        counts = torch.zeros(e, dtype=torch.int32, device=device)
        pointer = y.data_ptr()
        result = bf16_mega_moe(y, w1_in, w2_in, op, cumulative_local_expert_recv_stats=counts, activation_clamp=limit)
        assert result is None and y.data_ptr() == pointer
        return values, y, counts

    def backward(index, graph, dy=None):
        values, y, counts = graph
        y.backward(batches[index][3] if dy is None else dy)
        assert values[1].grad.dtype == values[1].dtype
        dx, dp, dw1, dw2 = (v.grad.cpu() for v in values)
        return dict(y=y.detach().cpu(), counts=counts.cpu(), dx=dx, dp=dp, dw1=dw1, dw2=dw2)

    def check(index, actual, expected):
        for name, tensor in actual.items():
            reference = expected[name]
            label = (rank, index, modes[index], name)
            assert tensor.dtype == reference.dtype and tensor.shape == reference.shape, label
            assert torch.equal(tensor.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8)), label

    def make():
        return SymmBuffer(
            group,
            e * size,
            m,
            topk,
            h,
            f,
            mma_type="bf16xbf16",
            need_grad=True,
            max_recv_tokens=m * size * e,
        )

    op = make()
    expect_error(make, "already owns")
    expected = [backward(i, forward(op, i)) for i in range(len(batches))]
    assert not torch.equal(expected[0]["dw1"], expected[1]["dw1"]), "same-plan microbatches must be distinguishable"
    pending = [forward(op, i) for i in range(len(batches))]
    # Reuse the same Plan on a second stream, including its context and workspace.
    last = len(pending) - 1
    plan = op._plan
    with torch.npu.stream(torch.npu.Stream()):
        replay = forward(op, last)
        assert op._plan is plan
        check(last, backward(last, replay), expected[last])
    for i in reversed(range(len(pending))):
        check(i, backward(i, pending.pop()), expected[i])

    # Hooks and framework redispatch can supply a fresh allocation on a third stream.
    transfer = torch.npu.Stream()

    def foreign_copy(tensor):
        caller = torch.npu.current_stream()
        transfer.wait_stream(caller)
        with torch.npu.stream(transfer):
            copied = tensor.clone()
            tensor.record_stream(transfer)
        caller.wait_stream(transfer)
        return copied

    def unpack(tensor):
        return foreign_copy(tensor) if tensor.dtype == torch.uint8 else tensor

    for i, (mode, _, _) in enumerate(modes):
        if i and modes[i - 1][0] == mode:
            continue
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
            graph = forward(op, i)
        dy = batches[i][3].T.contiguous().T
        check(i, backward(i, graph, dy), expected[i])
        del graph

        # Give the rebuilder identical dispatch bytes from a matching forward.
        saved_graph = forward(op, i)
        dispatch = saved_graph[1].grad_fn.saved_tensors[-1]
        del saved_graph
        op.save_dispatched_x = False
        op.dispatch_rebuilder = lambda source=dispatch: foreign_copy(source)
        check(i, backward(i, forward(op, i)), expected[i])
        op.save_dispatched_x = True
        op.dispatch_rebuilder = None
        del dispatch

    legacy = backward(0, forward(op, legacy_layout=True))
    for name in ("dw1", "dw2"):
        legacy[name] = legacy[name].transpose(1, 2)
    check(0, legacy, expected[0])
    for _ in range(args.stress_iterations):
        check(0, backward(0, forward(op)), expected[0])

    # Keep the original nonzero weights in dropped slots. Alternate first and
    # last slots, and drop every slot of one token to exercise zero reductions.
    for index in (0, 2):  # BF16 and FP32 routing weights.
        routes = batches[index][1].cpu()
        dropped = torch.zeros_like(routes, dtype=torch.bool)
        dropped[::2, 0] = True
        dropped[1::2, -1] = True
        dropped[0] = True
        # One rank publishes no routes while its experts still receive peer tokens.
        asymmetric = torch.ones_like(dropped) if rank == 0 else torch.zeros_like(dropped)
        asymmetric[:, -2:] = True
        for mask in (dropped, asymmetric, torch.ones_like(dropped)):
            expected_counts = torch.bincount(routes[~mask].long(), minlength=e * size).to(torch.int32)
            dist.all_reduce(expected_counts, group=group)
            padded = routes.masked_fill(mask, -1).to(device)
            actual = backward(index, forward(op, index, routes_override=padded))
            # MA zeroes unused weights. An ignored weight must not change any result.
            zeroed = batches[index][2].masked_fill(mask.to(device), 0)
            compact = backward(index, forward(op, index, routes_override=padded, weights_override=zeroed))
            check(index, compact, actual)
            # Keep all expert IDs valid as a control. Zero-weight routes contribute
            # nothing to y or dx, but their own dp need not be zero.
            reference = backward(index, forward(op, index, weights_override=zeroed))
            for name in ("y", "dx"):
                torch.testing.assert_close(compact[name], reference[name])
            torch.testing.assert_close(compact["dp"][~mask], reference["dp"][~mask])
            local_counts = expected_counts[rank * e : (rank + 1) * e]
            assert torch.equal(actual["counts"], local_counts)
            assert torch.count_nonzero(actual["dp"][mask]) == 0
            fully_dropped = mask.all(dim=1)
            assert torch.count_nonzero(actual["y"][fully_dropped]) == 0
            assert torch.count_nonzero(actual["dx"][fully_dropped]) == 0
            # Local experts can receive peer tokens even if this rank dropped every route.
            empty_experts = local_counts == 0
            assert torch.count_nonzero(actual["dw1"][empty_experts]) == 0
            assert torch.count_nonzero(actual["dw2"][empty_experts]) == 0
        check(index, backward(index, forward(op, index)), expected[index])
    op.destroy()
    op.destroy()
    expect_error(lambda: forward(op), "destroyed")
    op = make()
    check(0, backward(0, forward(op)), expected[0])
    op.destroy()
    dist.destroy_process_group()
    print(f"[LIFECYCLE] rank={rank} PASS", flush=True)


if __name__ == "__main__":
    main()
