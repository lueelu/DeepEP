"""Check both layer schedules against autograd with single-process CPU routing."""

from dataclasses import replace

import torch

from ..adapters import Context
from ..layer import MoELayer
from ..scenarios import LAYER_MODES
from .moe_layer_autograd import compute_moe_layer_autograd_reference


class LocalRoutingSimulator:
    """Simulate dispatch and combine with local tensor operations in one CPU process."""

    def __init__(self, experts):
        self.experts = experts

    def dispatch(self, x, routes, gates):
        token_rows, topk_slots = torch.nonzero(routes >= 0, as_tuple=True)
        expert_ids = routes[token_rows, topk_slots]
        order = torch.argsort(expert_ids, stable=True)
        token_rows, topk_slots, expert_ids = token_rows[order], topk_slots[order], expert_ids[order]
        dispatch_ctx = Context(
            None,
            torch.bincount(expert_ids, minlength=self.experts),
            token_rows,
            topk_slots,
            gates[token_rows, topk_slots],
            x.shape[0],
        )
        return x[token_rows], dispatch_ctx, None

    def wait(self, event):
        pass

    def unpack_expert_inputs(self, recv_tokens, dispatch_ctx):
        return recv_tokens, dispatch_ctx.expert_gates, dispatch_ctx.expert_counts

    def cached_dispatch(self, dy, dispatch_ctx):
        return dy[dispatch_ctx.token_rows], None

    def pack_gradient(self, dy, dispatch_ctx):
        return dy

    def prepare_combine(self, x, dispatch_ctx):
        return x

    def combine(self, x, dispatch_ctx):
        out = torch.zeros((dispatch_ctx.received_rows, x.shape[-1]), device=x.device, dtype=x.dtype)
        out.index_add_(0, dispatch_ctx.token_rows, x)
        return out, None

    def destroy(self):
        pass


def run_local_cpu_check(config):
    # Small, independent float64 mathematical check, explicitly not an NPU result.
    small = replace(
        config,
        tokens=min(config.tokens, 5),
        hidden=min(config.hidden, 8),
        experts=4,
        ep=4,
        topk=min(config.topk, 2),
        width=min(config.width, 4),
        shared_width=min(config.shared_width, 4),
        wgrad_backend="gmm_add",
    )
    layer = MoELayer(small, LocalRoutingSimulator(small.experts))
    reference = compute_moe_layer_autograd_reference(layer.data, small.clamp)
    checked = []
    with torch.no_grad():
        for name, parallel in LAYER_MODES.items():
            layer.reset_expert_gradients()
            actual, _ = layer.forward_backward(parallel=parallel)
            for key in reference:
                torch.testing.assert_close(actual[key], reference[key], rtol=1e-10, atol=1e-12)
            checked.append(name)
    return dict(
        scope="CPU_float64_local_routing_math_check_not_EP4_hardware",
        passed=True,
        shape=small.dictionary(),
        checked_modes=checked,
        checked_outputs=list(reference),
        performance_available=False,
    )
