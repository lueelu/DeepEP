"""Full-layer scheduling and isolated recompute dispatch diagnostic."""

from dataclasses import replace

import torch
from .model import (
    MoEMath,
    initialize_moe_data,
    expert_forward,
    weight_expert_rows,
    expert_dgrad,
    expert_wgrad,
    shared_forward,
    shared_backward,
    attention_replay,
)
from .adapters import LocalRoutingReference
from .scenarios import DIAGNOSTICS, CONTROLS, LAYER_MODES


class NPUEventTimer:
    def __init__(self):
        self.events = {}

    def mark(self, name):
        event = torch.npu.Event(enable_timing=True)
        event.record()
        self.events[name] = event

    def results(self, pairs):
        self.events["end"].synchronize()
        return {key: self.events[start].elapsed_time(self.events[end]) * 1000 for key, start, end in pairs}


class MoELayer:
    def __init__(self, config, adapter, rank=0, *, ops=None, pointer=None):
        npu = ops is not None
        self.config, self.adapter = config, adapter
        self.math = MoEMath(ops, pointer)
        self.data = initialize_moe_data(
            config, rank, "npu" if npu else "cpu", torch.bfloat16 if npu else torch.float64, all_experts=not npu
        )
        dtype = torch.float32 if npu else torch.float64
        self.expert_dw1 = torch.zeros_like(self.data["w1"], dtype=dtype)
        self.expert_dw2 = torch.zeros_like(self.data["w2"], dtype=dtype)
        self.attention_fixture = None

    def reset_expert_gradients(self):
        self.expert_dw1.zero_()
        self.expert_dw2.zero_()

    def forward_backward(self, *, parallel=False, timed=False, check_wgrad=None):
        data = self.data
        config = self.config
        adapter = self.adapter
        timer = NPUEventTimer() if timed else None

        def mark(name):
            if timer:
                timer.mark(name)

        mark("start")
        mark("forward_dispatch_start")
        with torch.profiler.record_function("moe/forward_dispatch/shared_expert_forward"):
            recv_tokens, dispatch_ctx, completion_event = adapter.dispatch(data["x"], data["routes"], data["gates"])
            if not parallel:
                adapter.wait(completion_event)
            shared_output, shared_ctx = shared_forward(data["x"], data["sw1"], data["sw2"], config.clamp)
            if parallel:
                adapter.wait(completion_event)
        mark("forward_dispatch_end")
        x, gates, expert_counts = adapter.unpack_expert_inputs(recv_tokens, dispatch_ctx)
        with torch.profiler.record_function("moe/experts_forward"):
            expert_output, expert_ctx = expert_forward(
                self.math, x, data["w1"], data["w2"], expert_counts, config.clamp
            )
            weighted_output = weight_expert_rows(expert_output, gates)
            combine_input = adapter.prepare_combine(weighted_output, dispatch_ctx)
        routed_output, completion_event = adapter.combine(combine_input, dispatch_ctx)
        adapter.wait(completion_event)
        y = routed_output + shared_output
        mark("backward_cached_dispatch_start")
        with torch.profiler.record_function("moe/backward_cached_dispatch/shared_backward_optional_expert_recompute"):
            dy, completion_event = adapter.cached_dispatch(data["dy"], dispatch_ctx)
            if not parallel:
                adapter.wait(completion_event)
            shared_dx, shared_dw1, shared_dw2 = shared_backward(data["dy"], data["sw1"], data["sw2"], shared_ctx)
            if config.recompute_experts:
                _, expert_ctx = expert_forward(self.math, x, data["w1"], data["w2"], expert_counts, config.clamp)
            if parallel:
                adapter.wait(completion_event)
        mark("backward_cached_dispatch_end")
        with torch.profiler.record_function("moe/pack_cached_gradient"):
            dy = adapter.pack_gradient(dy, dispatch_ctx)
        with torch.profiler.record_function("moe/experts_dgrad"):
            packed_expert_dx, wgrad_ctx = expert_dgrad(
                self.math, dy, gates, data["w1t"], data["w2t"], expert_counts, expert_ctx
            )
            combine_input = adapter.prepare_combine(packed_expert_dx, dispatch_ctx)
        # Capture only after aggregate/casts have produced the final communication input.
        mark("backward_combine_start")
        with torch.profiler.record_function("moe/backward_combine/expert_wgrad"):
            dx, completion_event = adapter.combine(combine_input, dispatch_ctx)
            if not parallel:
                adapter.wait(completion_event)
            expert_wgrad(self.math, wgrad_ctx, expert_counts, self.expert_dw1, self.expert_dw2)
            if parallel:
                adapter.wait(completion_event)
        mark("backward_combine_end")
        dx = dx + shared_dx
        mark("end")
        if check_wgrad is not None:
            check_wgrad(wgrad_ctx, expert_counts)
        outputs = dict(
            Y=y,
            dX=dx,
            expert_dW1=self.expert_dw1,
            expert_dW2=self.expert_dw2,
            shared_dW1=shared_dw1,
            shared_dW2=shared_dw2,
        )
        times = (
            timer.results(
                [
                    ("total_us", "start", "end"),
                    ("forward_dispatch_window_us", "forward_dispatch_start", "forward_dispatch_end"),
                    (
                        "backward_cached_dispatch_window_us",
                        "backward_cached_dispatch_start",
                        "backward_cached_dispatch_end",
                    ),
                    ("backward_combine_window_us", "backward_combine_start", "backward_combine_end"),
                ]
            )
            if timer
            else {}
        )
        return outputs, times

    def prepare_windows(self, cases):
        """Allocate attention proxy weights outside timed windows, only when needed."""
        if "recompute_dispatch" not in cases or self.attention_fixture is not None:
            return
        config = self.config
        x = self.data["x"][: min(config.tokens, config.attention_tokens)]
        generator = torch.Generator().manual_seed(config.seed + 50000)
        width = config.attention_heads * config.attention_head_dim

        def rand(shape):
            return (torch.randn(shape, generator=generator) * 0.1).to(device=x.device, dtype=x.dtype)

        self.attention_fixture = (
            x,
            rand((config.hidden, 3 * width)),
            rand((width, config.hidden)),
            config.attention_heads,
        )

    def run_diagnostic_window(self, case, control, *, timed=True):
        """Measure recompute dispatch and the isolated attention proxy."""
        if case not in DIAGNOSTICS or control not in CONTROLS:
            raise ValueError("Unknown window/control")
        if self.attention_fixture is None:
            raise RuntimeError("Prepare recompute dispatch attention fixture before timing")
        data = self.data
        adapter = self.adapter
        timer = NPUEventTimer() if timed else None
        if timer:
            timer.mark("start")
        comm = control != "compute_only"
        compute = control != "comm_only"
        completion_event = None
        communication_output = compute_output = None
        if comm:
            communication_output, dispatch_ctx, completion_event = adapter.dispatch(
                data["x"], data["routes"], data["gates"]
            )
        if control == "serial":
            adapter.wait(completion_event)
        if compute:
            compute_output = attention_replay(*self.attention_fixture)
        if completion_event is not None and control != "serial":
            adapter.wait(completion_event)
        if timer:
            timer.mark("end")
            return timer.results([("window_us", "start", "end")])["window_us"]
        if comm:
            # Fresh receive order is not a stable oracle. Validate an identity
            # roundtrip outside timing instead of comparing transport row order.
            packed, gates, _ = adapter.unpack_expert_inputs(communication_output, dispatch_ctx)
            weighted_output = weight_expert_rows(packed, gates)
            communication_output, event = adapter.combine(
                adapter.prepare_combine(weighted_output, dispatch_ctx), dispatch_ctx
            )
            adapter.wait(event)
        return dict(communication_output=communication_output, compute_output=compute_output)


def autograd_reference(data, clamp_limit=0):
    """Independent route-by-expert graph: no adapter, no manual dgrad/wgrad code."""
    x, w1, w2, sw1, sw2 = [data[k].detach().clone().requires_grad_() for k in ("x", "w1", "w2", "sw1", "sw2")]
    routes, gates = data["routes"], data["gates"]
    y = torch.zeros_like(x)
    for expert_id in range(w1.shape[0]):
        rows, slots = torch.nonzero(routes == expert_id, as_tuple=True)
        pre_activation = x[rows] @ w1[expert_id]
        left, right = pre_activation.chunk(2, dim=-1)
        if clamp_limit:
            left, right = left.clamp(-clamp_limit, clamp_limit), right.clamp(-clamp_limit, clamp_limit)
        expert_output = (torch.nn.functional.silu(left) * right) @ w2[expert_id]
        y = y.index_add(0, rows, expert_output * gates[rows, slots, None])
    left, right = (x @ sw1).chunk(2, dim=-1)
    if clamp_limit:
        left, right = left.clamp(-clamp_limit, clamp_limit), right.clamp(-clamp_limit, clamp_limit)
    y = y + (torch.nn.functional.silu(left) * right) @ sw2
    dx, expert_dw1, expert_dw2, shared_dw1, shared_dw2 = torch.autograd.grad(
        (y * data["dy"]).sum(), (x, w1, w2, sw1, sw2)
    )
    return dict(Y=y, dX=dx, expert_dW1=expert_dw1, expert_dW2=expert_dw2, shared_dW1=shared_dw1, shared_dW2=shared_dw2)


def cpu_check(config):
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
    layer = MoELayer(small, LocalRoutingReference(small.experts))
    reference = autograd_reference(layer.data, small.clamp)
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
