"""Four CPU/Gloo ranks check EP partitioning only; never DeepEP or NPU performance.

Run with python -m torch.distributed.run --nproc-per-node=4
--module benchmarks.moe_overlap.cpu_reference --out <new output directory>.
"""

import argparse
import datetime
import json
from pathlib import Path

import torch
import torch.distributed as dist
from benchmarks.moe_overlap.adapters import DispatchContext
from benchmarks.moe_overlap.config import Config
from benchmarks.moe_overlap.scenarios import LAYER_MODES
from benchmarks.moe_overlap.layer import MoELayer, autograd_reference
from benchmarks.moe_overlap.model import initialize_moe_data


class GlooRoutingReference:
    def __init__(self, config, rank):
        self.config, self.rank = config, rank

    def gather(self, x):
        parts = [torch.empty_like(x) for _ in range(4)]
        dist.all_gather(parts, x)
        return torch.cat(parts)

    def dispatch(self, x, routes, gates):
        global_tokens, global_routes, global_gates = self.gather(x), self.gather(routes), self.gather(gates)
        experts_per_rank = self.config.experts // 4
        first_expert_id = self.rank * experts_per_rank
        token_rows, topk_slots = torch.nonzero(
            (global_routes >= first_expert_id) & (global_routes < first_expert_id + experts_per_rank), as_tuple=True
        )
        expert_ids = global_routes[token_rows, topk_slots] - first_expert_id
        order = torch.argsort(expert_ids, stable=True)
        token_rows, topk_slots, expert_ids = token_rows[order], topk_slots[order], expert_ids[order]
        dispatch_ctx = DispatchContext(
            None,
            torch.bincount(expert_ids, minlength=experts_per_rank),
            token_rows,
            topk_slots,
            global_gates[token_rows, topk_slots],
            global_tokens.shape[0],
        )
        return global_tokens[token_rows], dispatch_ctx, None

    def wait(self, event):
        pass

    def unpack_expert_inputs(self, recv_tokens, dispatch_ctx):
        return recv_tokens, dispatch_ctx.expert_gates, dispatch_ctx.expert_counts

    def cached_dispatch(self, dy, dispatch_ctx):
        return self.gather(dy)[dispatch_ctx.token_rows], None

    def pack_gradient(self, dy, dispatch_ctx):
        return dy

    def prepare_combine(self, x, dispatch_ctx):
        return x

    def combine(self, x, dispatch_ctx):
        total = torch.zeros((dispatch_ctx.received_rows, x.shape[1]), dtype=x.dtype)
        total.index_add_(0, dispatch_ctx.token_rows, x)
        dist.all_reduce(total)
        return total[self.rank * self.config.tokens : (self.rank + 1) * self.config.tokens].clone(), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--recompute-experts", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=60))
    rank = dist.get_rank()
    if dist.get_world_size() != 4:
        raise ValueError("Four CPU ranks required")
    try:
        config = Config(
            tokens=3,
            hidden=4,
            experts=8,
            topk=2,
            width=3,
            shared_width=3,
            recompute_experts=args.recompute_experts,
        )
        data = []
        for source_rank in range(4):
            rank_data = initialize_moe_data(config, source_rank, "cpu", torch.float64, all_experts=True)
            # Deliberate uneven routing and one globally empty expert.
            rank_data["routes"].remainder_(7)
            if source_rank == 0:
                rank_data["routes"].zero_()
            data.append(rank_data)
        expected_outputs = autograd_reference(data[rank])
        global_data = dict(data[0])
        for key in ("x", "dy", "routes", "gates"):
            global_data[key] = torch.cat([rank_data[key] for rank_data in data])
        global_data["sw1"] = torch.zeros_like(global_data["sw1"])
        global_data["sw2"] = torch.zeros_like(global_data["sw2"])
        global_reference = autograd_reference(global_data)
        local_data = initialize_moe_data(config, rank, "cpu", torch.float64, all_experts=False)
        local_data["routes"] = data[rank]["routes"]
        layer = MoELayer(config, GlooRoutingReference(config, rank))
        layer.data = local_data
        layer.expert_dw1 = torch.zeros_like(local_data["w1"])
        layer.expert_dw2 = torch.zeros_like(local_data["w2"])
        experts_per_rank = config.experts // 4
        expected_outputs["expert_dW1"] = global_reference["expert_dW1"][
            rank * experts_per_rank : (rank + 1) * experts_per_rank
        ]
        expected_outputs["expert_dW2"] = global_reference["expert_dW2"][
            rank * experts_per_rank : (rank + 1) * experts_per_rank
        ]
        checked = []
        with torch.no_grad():
            for mode, parallel in LAYER_MODES.items():
                layer.reset_expert_gradients()
                actual, _ = layer.forward_backward(parallel=parallel)
                for key in expected_outputs:
                    torch.testing.assert_close(actual[key], expected_outputs[key], rtol=1e-10, atol=1e-12)
                checked.append(mode)
        dest = args.out / f"rank{rank}"
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "result.json").write_text(
            json.dumps(
                dict(
                    rank=rank,
                    passed=True,
                    checked_modes=checked,
                    scope="CPU_Gloo_EP4_routing_and_gradients_not_DeepEP_NPU",
                    performance_available=False,
                ),
                indent=2,
            )
        )
        dist.barrier()
        if rank == 0:
            print(
                "CPU_GLOO_EP4_MATH_PASSED: 4 ranks, selected modes, all six outputs; no NPU performance claim",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
