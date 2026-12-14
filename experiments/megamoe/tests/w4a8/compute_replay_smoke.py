# Copyright (c) 2026, Lu Lu

"""Hardware smoke: torchrun --standalone --nproc-per-node=8 compute_replay_smoke.py."""

import os

import numpy as np
import torch
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe
from deep_ep_experimental.megamoe.reference import make_weights, quantize_input


def require_priming(buffer):
    try:
        buffer.enable_compute_replay()
    except RuntimeError as error:
        if "priming forward" not in str(error):
            raise
    else:
        raise AssertionError("Compute replay was enabled without a new eager full forward")


def to_device(array, dtype):
    return torch.from_numpy(array).npu().view(dtype)


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    hidden, intermediate, top_k = 1024, 256, 2
    large, small, local_experts = 16, 8, 2
    buffer = SymmBuffer(
        group,
        group.size() * local_experts,
        large,
        top_k,
        hidden,
        intermediate,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
    )
    graphs = []
    try:
        raw = make_weights(local_experts, hidden, intermediate, 812 + group.rank())
        weights = transform_weights_for_mega_moe(
            *((to_device(data, torch.uint8), to_device(scale, torch.float8_e8m0fnu)) for data, scale in raw),
            layout="tiled",
            keep_planar=False,
        )
        generator = np.random.default_rng(924 + group.rank())
        activation, scale = quantize_input(generator.normal(0, 0.2, (large, hidden)).astype(np.float32))
        buffer.x.copy_(to_device(activation, torch.float8_e4m3fn))
        buffer.x_sf.copy_(to_device(scale, torch.float8_e8m0fnu))
        routes = (np.arange(large)[:, None] + 2 * group.rank() + np.arange(top_k)) % buffer.num_experts
        buffer.topk_idx.copy_(torch.from_numpy(routes.astype(np.int32)))
        buffer.topk_weights.fill_(0.5)

        def output_for(bs):
            return torch.full((bs, hidden), float("nan"), dtype=torch.bfloat16, device="npu")

        def forward(output):
            fp8_fp4_mega_moe(output, *weights, buffer)

        def capture(bs):
            buffer.prepare(bs)
            reference, output = output_for(bs), output_for(bs)
            forward(reference)
            torch.npu.synchronize()
            assert torch.isfinite(reference.cpu()).all()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                forward(output)
            require_priming(buffer)
            graphs.append((graph, output, reference.cpu()))

        capture(large)
        capture(small)
        for graph, output, reference in graphs:
            output.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
        del graph, output, reference

        buffer.prepare(large)
        require_priming(buffer)
        primed = output_for(large)
        forward(primed)
        buffer.enable_compute_replay()
        sentinel = output_for(large)
        forward(sentinel)
        assert torch.isnan(sentinel.cpu()).all()

        buffer.disable_compute_replay()
        require_priming(buffer)
        forward(sentinel)
        torch.testing.assert_close(sentinel.cpu(), primed.cpu(), rtol=0, atol=0)
        group.barrier("compute replay verified")
        if group.rank() == 0:
            print("PASS: retained full graphs and eager compute replay lifecycle", flush=True)
    finally:
        graphs.clear()
        buffer.destroy()


if __name__ == "__main__":
    main()
