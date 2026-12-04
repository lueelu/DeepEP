"""Device regression: torchrun --nproc_per_node=2 check_aggregate_fastpaths.py.

One Buffer per rank. No communication timing claims; checks aggregate against
an independent ordered CPU reference and fresh/cached expand across core counts.
"""

import argparse
import os

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep import Buffer, Config
from deep_ep.backends.direct.expand import ExpandHandle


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


def check(buffer, hidden, dtype, repeats):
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
    handle = ExpandHandle(None, None, mapping_npu, [7], len(mapping), 7, 4, 1)
    device_cores = buffer._native.num_device_aiv()
    for cores in dict.fromkeys([8, min(32, device_cores), device_cores, 0]):
        config = Config(cores) if cores else None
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
                actual, returned, event = buffer.aggregate(
                    source_npu,
                    handle,
                    topk_weights=weights_npu,
                    expanded_values=values_npu,
                    config=config,
                    async_finish=True,
                    allocate_on_comm_stream=True,
                )
                event.current_stream_wait()
                host = actual.cpu()
                torch.testing.assert_close(host, reference_x, rtol=0, atol=0, equal_nan=True)
                if not weighted:
                    assert torch.equal(host[1::4].view(torch.int16), reference_x[1::4].view(torch.int16))
                assert torch.equal(host[0::4].view(torch.int16), torch.zeros_like(host[0::4], dtype=torch.int16))
                torch.testing.assert_close(returned.cpu(), reference_values, rtol=0, atol=0)

    # Empty partitions must drain only initialized events, with no source reads.
    for count in (0, 1):
        empty_map = torch.full((count, 4), -1, dtype=torch.int32).npu()
        empty_handle = ExpandHandle(None, None, empty_map, [0], count, 0, 4, 1)
        out, returned, event = buffer.aggregate(
            x[:0].npu(),
            empty_handle,
            config=Config(8),
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        event.current_stream_wait()
        assert returned is None
        assert torch.equal(out.cpu(), torch.zeros((count, hidden), dtype=dtype))

    # The same expert-major mapping must remain valid when cached expand uses
    # a different core count. Check output against a CPU stable expert grouping.
    rows = x[:3].npu()
    routes = torch.tensor([[0, 1], [1, -1], [0, -1]], dtype=torch.int64)
    expected = x[[0, 2, 0, 1]]
    for config in (None, Config(8)):
        expanded, _, h, event = buffer.expand(
            rows,
            recv_topk_idx=routes.npu(),
            num_tokens_per_expert=[2, 2],
            config=config,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        event.current_stream_wait()
        torch.testing.assert_close(expanded.cpu(), expected, rtol=0, atol=0)
        cached, _, same_handle, event = buffer.expand(
            rows,
            handle=h,
            config=Config(8) if config is None else None,
            async_finish=True,
            allocate_on_comm_stream=True,
        )
        event.current_stream_wait()
        assert same_handle is h
        torch.testing.assert_close(cached.cpu(), expected, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", nargs="+", type=int, default=[1, 65, 2816, 4096, 32769])
    parser.add_argument("--repeats", type=int, default=10)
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
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    buffer = Buffer(dist.group.WORLD, num_nvl_bytes=64 << 20, machine_type="global_clos", explicitly_destroy=True)
    try:
        for dtype in (torch.bfloat16, torch.float16):
            for hidden in args.hidden:
                check(buffer, hidden, dtype, args.repeats)
                print(f"PASS rank={dist.get_rank()} dtype={dtype} hidden={hidden}", flush=True)
        torch.npu.synchronize()
        dist.barrier()
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
