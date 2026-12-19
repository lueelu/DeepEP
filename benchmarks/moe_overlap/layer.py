"""Full-layer scheduling and isolated recompute dispatch diagnostic."""

import torch

from .config import LAYER_OUTPUTS, LAYER_WINDOWS, REPLAY_MODES
from .model import (
    initialize_moe_data,
    expert_forward,
    weight_expert_rows,
    expert_dgrad,
    expert_wgrad,
    shared_forward,
    shared_backward,
    attention_replay,
)


def compare_outputs(serial, parallel, config, names=LAYER_OUTPUTS):
    """Compare each output matrix separately, including each routed expert's gradients."""
    for name in names:
        expected, actual = serial[name], parallel[name]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError(f"{name} shape or dtype differs between schedules")

        # Reduce only matrix dimensions so a busy expert cannot hide a missed one.
        expected = expected.float()
        error = (actual.float() - expected).abs_()
        scale = expected.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        error_rms = error.square().mean(dim=(-2, -1), keepdim=True).sqrt()
        # Relative L2 without division. An all-zero reference requires an exact zero.
        norm_ok = torch.isfinite(scale) & (error_rms <= config.precision_rtol * scale)
        limit = expected.abs().mul_(config.precision_rtol).add_(config.precision_atol * scale)
        if not (norm_ok.all() & (error <= limit).all()).item():
            raise AssertionError(f"{name} mismatch between schedules (max error {error.max().item():g})")


class NPUEventTimer:
    """Record NPU events only for timed runs. Read all durations after the last event."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.events = {}

    def mark(self, name):
        if self.enabled:
            event = torch.npu.Event(enable_timing=True)
            event.record()
            self.events[name] = event

    def finish(self):
        if self.enabled:
            self.mark("end")
            self.events["end"].synchronize()

    def elapsed_us(self, start="start", end="end"):
        return self.events[start].elapsed_time(self.events[end]) * 1000


class MoELayer:
    def __init__(self, config, adapter, rank):
        self.config, self.adapter = config, adapter
        self.data = initialize_moe_data(config, rank)
        self.expert_dw1 = torch.zeros_like(self.data["w1"], dtype=torch.float32)
        self.expert_dw2 = torch.zeros_like(self.data["w2"], dtype=torch.float32)

    def reset_expert_gradients(self):
        self.expert_dw1.zero_()
        self.expert_dw2.zero_()

    def forward_backward(self, *, parallel=False, timed=False):
        data = self.data
        config = self.config
        adapter = self.adapter
        timer = NPUEventTimer(timed)

        timer.mark("start")
        timer.mark("forward_dispatch_start")
        with torch.profiler.record_function("moe/forward_dispatch/shared_expert_forward"):
            recv_tokens, dispatch_ctx, completion_event = adapter.dispatch(data["x"], data["routes"], data["gates"])
            if not parallel:
                adapter.wait(completion_event)
            shared_output, shared_ctx = shared_forward(data["x"], data["sw1"], data["sw2"], config.clamp)
            if parallel:
                adapter.wait(completion_event)
        timer.mark("forward_dispatch_end")
        x, gates, expert_counts = adapter.unpack_expert_inputs(recv_tokens, dispatch_ctx)
        with torch.profiler.record_function("moe/experts_forward"):
            expert_output, expert_ctx = expert_forward(x, data["w1"], data["w2"], expert_counts, config.clamp)
            weighted_output = weight_expert_rows(expert_output, gates)
            combine_input = adapter.prepare_combine(weighted_output, dispatch_ctx)
        routed_output, completion_event = adapter.combine(combine_input, dispatch_ctx)
        adapter.wait(completion_event)
        y = routed_output + shared_output
        timer.mark("backward_cached_dispatch_start")
        with torch.profiler.record_function("moe/backward_cached_dispatch/shared_backward_optional_expert_recompute"):
            dy, completion_event = adapter.cached_dispatch(data["dy"], dispatch_ctx)
            if not parallel:
                adapter.wait(completion_event)
            shared_dx, shared_dw1, shared_dw2 = shared_backward(data["dy"], data["sw1"], data["sw2"], shared_ctx)
            if config.recompute_experts:
                _, expert_ctx = expert_forward(x, data["w1"], data["w2"], expert_counts, config.clamp)
            if parallel:
                adapter.wait(completion_event)
        timer.mark("backward_cached_dispatch_end")
        with torch.profiler.record_function("moe/pack_cached_gradient"):
            dy = adapter.pack_gradient(dy, dispatch_ctx)
        with torch.profiler.record_function("moe/experts_dgrad"):
            packed_expert_dx, wgrad_ctx = expert_dgrad(dy, gates, data["w1t"], data["w2t"], expert_counts, expert_ctx)
            combine_input = adapter.prepare_combine(packed_expert_dx, dispatch_ctx)
        # Capture only after aggregate/casts have produced the final communication input.
        timer.mark("backward_combine_start")
        with torch.profiler.record_function("moe/backward_combine/expert_wgrad"):
            dx, completion_event = adapter.combine(combine_input, dispatch_ctx)
            if not parallel:
                adapter.wait(completion_event)
            expert_wgrad(wgrad_ctx, expert_counts, self.expert_dw1, self.expert_dw2)
            if parallel:
                adapter.wait(completion_event)
        timer.mark("backward_combine_end")
        dx = dx + shared_dx
        timer.finish()
        outputs = dict(
            Y=y,
            dX=dx,
            expert_dW1=self.expert_dw1,
            expert_dW2=self.expert_dw2,
            shared_dW1=shared_dw1,
            shared_dW2=shared_dw2,
        )
        times = {}
        if timed:
            times["total_us"] = timer.elapsed_us()
            for name in LAYER_WINDOWS:
                times[f"{name}_window_us"] = timer.elapsed_us(f"{name}_start", f"{name}_end")
        return outputs, times


class RecomputeDispatch:
    """Pair fresh dispatch with attention replay, separately from the MoE forward/backward pass.

    Both consume saved tokens. No MoE gradient consumes the attention result.
    """

    def __init__(self, config, adapter, data):
        self.adapter = adapter
        self.x, self.routes, self.gates = data["x"], data["routes"], data["gates"]
        tokens = self.x[: min(config.tokens, config.attention_tokens)]
        generator = torch.Generator().manual_seed(config.seed + 50000)
        width = config.attention_heads * config.attention_head_dim

        qkv_weight = torch.randn((config.hidden, 3 * width), generator=generator) * 0.1
        out_weight = torch.randn((width, config.hidden), generator=generator) * 0.1
        self.attention_fixture = (tokens, qkv_weight.to(tokens), out_weight.to(tokens), config.attention_heads)

    def run(self, control, *, timed=True):
        if control not in REPLAY_MODES:
            raise ValueError("Unknown recompute dispatch control")
        adapter = self.adapter
        timer = NPUEventTimer(timed)
        timer.mark("start")
        comm = control != "compute_only"
        compute = control != "comm_only"
        completion_event = None
        communication_output = compute_output = None
        if comm:
            communication_output, dispatch_ctx, completion_event = adapter.dispatch(self.x, self.routes, self.gates)
        if control == "serial":
            adapter.wait(completion_event)
        if compute:
            compute_output = attention_replay(*self.attention_fixture)
        if completion_event is not None and control != "serial":
            adapter.wait(completion_event)
        if timed:
            timer.finish()
            return timer.elapsed_us()
        if comm:
            # Compare schedules in source-token order after an untimed round trip.
            packed, gates, _ = adapter.unpack_expert_inputs(communication_output, dispatch_ctx)
            weighted_output = weight_expert_rows(packed, gates)
            communication_output, event = adapter.combine(
                adapter.prepare_combine(weighted_output, dispatch_ctx), dispatch_ctx
            )
            adapter.wait(event)
        return dict(communication_output=communication_output, compute_output=compute_output)
