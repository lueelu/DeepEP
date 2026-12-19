"""Device regression: python check_token_layout.py --device 0.

No Buffer, process group or SHMEM initialization. Checks unpermute against an
independent ordered CPU reference and fresh/cached permute across NPU streams.
"""

import argparse
import os

import torch
import torch_npu  # noqa: F401

from deep_ep import unpermute, permute


def reference(x, mapping, weights):
    out = torch.zeros((len(mapping), x.shape[1]), dtype=x.dtype)
    for row, routes in enumerate(mapping.tolist()):
        slots = [slot for slot in routes if slot >= 0]
        if len(slots) == 1 and weights is None:
            out[row].copy_(x[slots[0]])
            continue
        acc = torch.zeros(x.shape[1], dtype=torch.float32)
        for slot in slots:
            contribution = x[slot].float()
            if weights is not None:
                contribution = contribution * weights[slot]
            acc.add_(contribution)
        out[row] = acc.to(x.dtype)
    return out


def check(hidden, dtype, repeats):
    # Interleave empty, single and multi-contribution rows within each core's
    # ownership. Odd hidden sizes exercise compact GM strides and DMA tails.
    mapping = torch.tensor(
        [[-1, -1, -1, -1], [-1, 0, -1, -1], [1, -1, 2, -1], [3, 4, 5, 6]] * 33,
        dtype=torch.int32,
    )
    x = (torch.arange(7 * hidden).remainder(65).reshape(7, hidden).float() - 32).div(8).to(dtype)
    weights = torch.tensor([0.5, -0.25, 1.0, 2.0, 0.0, -1.0, 0.125])
    values = torch.arange(7, dtype=torch.float32).div(4)
    mapping_npu = mapping.npu()
    # Zero queries the native device AIV count rather than assuming 64 cores.
    for cores in (8, 0):
        for weighted in (False, True):
            source = x.clone()
            if not weighted:
                # Identity rows must preserve signed zero, subnormal and NaN
                # bits; no arithmetic or cast is used to form these patterns.
                bits = (
                    [0, -32768, 1, 32640, -128, 32705, 32641]
                    if dtype == torch.bfloat16
                    else [0, -32768, 1, 31744, -1024, 32257, 31745]
                )
                source[0].view(torch.int16).copy_(
                    torch.tensor(bits, dtype=torch.int16).repeat((hidden + 6) // 7)[:hidden]
                )
            reference_x = reference(source, mapping, weights if weighted else None)
            reference_values = torch.where(mapping >= 0, values[mapping.clamp_min(0).long()], 0.0)
            source_npu = source.npu()
            weights_npu = weights.npu() if weighted else None
            values_npu = values.npu()
            for _ in range(repeats):
                actual, returned = unpermute(
                    source_npu,
                    mapping_npu,
                    topk_weights=weights_npu,
                    expanded_values=values_npu,
                    num_sms=cores,
                )
                host = actual.cpu()
                torch.testing.assert_close(host, reference_x, rtol=0, atol=0, equal_nan=True)
                if not weighted:
                    assert torch.equal(host[1::4].view(torch.int16), reference_x[1::4].view(torch.int16))
                assert torch.equal(host[0::4].view(torch.int16), torch.zeros_like(host[0::4], dtype=torch.int16))
                torch.testing.assert_close(returned.cpu(), reference_values, rtol=0, atol=0)

    # Empty partitions must drain only initialized events, with no source reads.
    for count in (0, 1):
        empty_map = torch.full((count, 4), -1, dtype=torch.int32).npu()
        out, returned = unpermute(
            x[:0].npu(),
            empty_map,
            num_sms=8,
        )
        assert returned is None
        assert torch.equal(out.cpu(), torch.zeros((count, hidden), dtype=dtype))

    # The same expert-major mapping must remain valid when cached permute uses
    # a different core count. Check output against a CPU stable expert grouping.
    rows = x[:3].npu()
    routes = torch.tensor([[0, 1], [1, -1], [0, -1]], dtype=torch.int64)
    expected = x[[0, 2, 0, 1]]
    for cores in (0, 8):
        expanded, _, h = permute(
            rows,
            topk_idx=routes.npu(),
            num_tokens_per_expert=[2, 2],
            num_sms=cores,
        )
        # E=2 gives two padded int32 vectors before the 3 x 2 mapping.
        routes_storage = h.expert_offsets.untyped_storage()
        assert h.actual_expert_counts.untyped_storage() is routes_storage
        assert h.recv_to_expanded_idx.untyped_storage() is routes_storage
        assert h.actual_expert_counts.storage_offset() == 8
        assert h.recv_to_expanded_idx.storage_offset() == 16
        assert routes_storage.nbytes() == (16 + routes.numel()) * 4
        assert expanded.untyped_storage() is not routes_storage
        torch.testing.assert_close(expanded.cpu(), expected, rtol=0, atol=0)
        cached, _, same_handle = permute(
            rows,
            handle=h,
            num_sms=8 if cores == 0 else 0,
        )
        assert same_handle is h
        torch.testing.assert_close(cached.cpu(), expected, rtol=0, atol=0)


def check_cross_stream():
    producer, local, consumer = (torch.npu.Stream() for _ in range(3))
    cpu_x = torch.arange(3 * 65).reshape(3, 65).remainder(32).to(torch.bfloat16)
    routes = torch.tensor([[0, 1], [1, -1], [0, -1]], dtype=torch.int64)
    weights = torch.tensor([[0.25, 0.5], [1.0, 0.0], [2.0, 0.0]], dtype=torch.float32)
    expected = cpu_x.clone()
    expected[0] *= 2
    for _ in range(20):
        with torch.npu.stream(producer):
            source = cpu_x.npu()
            routing = routes.npu()
            route_weights = weights.npu()
            ready = torch.npu.Event()
            ready.record()
        with torch.npu.stream(local):
            ready.wait()
            expanded, expanded_weights, handle = permute(source, routing, [2, 2], topk_weights=route_weights)
            # Record a reusable mapping on the consuming stream through the
            # unpermute entry below; callers provide ordering, not SHMEM state.
            done = torch.npu.Event()
            done.record()
        del source, routing, route_weights
        with torch.npu.stream(consumer):
            done.wait()
            result, result_weights = unpermute(expanded, handle=handle, expanded_values=expanded_weights, num_sms=8)
            # Drop producer-owned inputs before completion to exercise allocator
            # stream registration, including the layout tensors.
            del expanded, expanded_weights, handle
            for _ in range(4):
                torch.empty((1024, 65), device="npu", dtype=torch.bfloat16).fill_(17)
            torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
            torch.testing.assert_close(result_weights.cpu(), weights, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", nargs="+", type=int, default=[1, 65, 2816, 4096, 32769])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    args = parser.parse_args()
    if args.repeats < 1 or any(hidden < 1 for hidden in args.hidden):
        parser.error("hidden and repeats must be positive")
    # Ensure the precision assertion rejects a corrupted result.
    try:
        torch.testing.assert_close(torch.tensor([1.0]), torch.tensor([0.0]), rtol=0, atol=0)
    except AssertionError:
        pass
    else:
        raise AssertionError("precision checker did not detect corruption")
    torch.npu.set_device(args.device)
    for dtype in (torch.bfloat16, torch.float16):
        for hidden in args.hidden:
            check(hidden, dtype, args.repeats)
            print(f"PASS device={args.device} dtype={dtype} hidden={hidden}", flush=True)
    check_cross_stream()
    torch.npu.synchronize()
    print("PASS standalone operators and cross-stream lifetime", flush=True)


if __name__ == "__main__":
    main()
