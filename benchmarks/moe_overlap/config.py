"""MoE benchmark configuration shared by the command line and NPU schedules."""

from dataclasses import asdict, dataclass, fields
import math

from .._config import load_config as load_json

CASES = ("layer", "recompute_dispatch", "all")
LAYER_MODES = {"serial": False, "parallel": True}
LAYER_WINDOWS = ("forward_dispatch", "backward_cached_dispatch", "backward_combine")
LAYER_METRICS = tuple(f"{name}_window_us" for name in LAYER_WINDOWS) + ("total_us",)
LAYER_OUTPUTS = ("Y", "dX", "expert_dW1", "expert_dW2", "shared_dW1", "shared_dW2")
REPLAY_MODES = ("comm_only", "compute_only", "serial", "overlap")
REPLAY_OUTPUTS = ("communication_output", "compute_output")


@dataclass(frozen=True)
class Config:
    tokens: int = 4096
    hidden: int = 2816
    experts: int = 256
    topk: int = 8
    width: int = 768
    shared_width: int = 768
    ep: int = 4
    api: str = "v1_global_clos"
    num_sms: int = 32
    seed: int = 20260823
    warmup: int = 5
    iterations: int = 30
    repeats: int = 3
    profile_iterations: int = 0
    clamp: float = 0.0
    precision_rtol: float = 0.02
    precision_atol: float = 0.002  # Multiplier of the serial RMS for each output tensor.
    attention_tokens: int = 32
    attention_heads: int = 4
    attention_head_dim: int = 16
    recompute_experts: bool = False
    weight_init_std: float = 0.006
    dispatch_num_sms: int = 0
    combine_num_sms: int = 0
    reduce_num_sms: int = 0
    do_expand: bool = True
    compute_vector_cores: int | None = None

    def __post_init__(self):
        dimensions = ("tokens", "hidden", "experts", "topk", "width", "shared_width", "ep")
        attention = ("attention_tokens", "attention_heads", "attention_head_dim")
        for name in (*dimensions, *attention, "iterations", "repeats"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.ep not in (4, 16) or self.experts % self.ep or self.topk > self.experts:
            raise ValueError("Require EP4/EP16, divisible expert count and valid topk")
        if self.iterations < 2 or self.repeats < 2:
            raise ValueError("At least two iterations and two repeats required")
        for name in ("warmup", "profile_iterations", "compute_vector_cores"):
            value = getattr(self, name)
            if name == "compute_vector_cores" and value is None:
                continue
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("recompute_experts", "do_expand"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if (
            type(self.weight_init_std) not in (int, float)
            or not math.isfinite(self.weight_init_std)
            or self.weight_init_std <= 0
        ):
            raise ValueError("weight_init_std must be finite and positive")
        if type(self.clamp) not in (int, float) or not math.isfinite(self.clamp) or self.clamp < 0:
            raise ValueError("clamp must be finite and nonnegative")
        for name in ("precision_rtol", "precision_atol"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")

        if self.api not in ("v1_global_clos", "v2_elastic"):
            raise ValueError("Unsupported communication API")
        for name in ("num_sms", "dispatch_num_sms", "combine_num_sms", "reduce_num_sms"):
            value = getattr(self, name)
            if type(value) is not int or value < 0 or value % 2:
                raise ValueError(f"{name} must be nonnegative and even")
        if self.api == "v2_elastic" and self.num_sms:
            raise ValueError("V2 requires num_sms=0")
        if self.api == "v1_global_clos":
            if not self.do_expand:
                raise ValueError("do_expand=False requires V2")
            if self.dispatch_num_sms or self.combine_num_sms or self.reduce_num_sms:
                raise ValueError("Independent communication core controls require V2")


def load_config(path):
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(raw) - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError("Unknown configuration fields: " + ", ".join(sorted(unknown)))
    return Config(**raw)


def selected_cases(case):
    if case not in CASES:
        raise ValueError(f"Unknown benchmark case: {case}")
    return ("layer", "recompute_dispatch") if case == "all" else (case,)


def build_test_plan(config, case="layer"):
    cases = selected_cases(case)
    plan = dict(configuration=asdict(config), selected_case=case)
    if "layer" in cases:
        plan["layer"] = dict(modes=list(LAYER_MODES), metrics=LAYER_METRICS, correctness=LAYER_OUTPUTS)
    if "recompute_dispatch" in cases:
        plan["recompute_dispatch"] = dict(modes=REPLAY_MODES, metrics=["window_us"], correctness=REPLAY_OUTPUTS)
    return plan
