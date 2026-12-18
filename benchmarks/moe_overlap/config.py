"""Standard-library configuration and plan generation."""

from dataclasses import asdict, dataclass, fields
import math

from .._config import load_config as load_json

REFERENCE_DEEPEP_REVISION = "83252a54d2363734a706a7dd8368bebc3094af5a"

WINDOWS = {
    "forward_dispatch": dict(
        communication="forward_dispatch", computation="shared_expert_forward", relation="independent"
    ),
    "forward_combine": dict(
        communication="forward_combine",
        computation="output_add",
        relation="depends_on_communication",
        fidelity="output-add dependency control; excludes other same-layer computation",
    ),
    "recompute_dispatch": dict(
        communication="recompute_dispatch",
        computation="attention_recompute_proxy",
        relation="independent",
        fidelity="isolated eager attention replay; not full checkpoint recomputation",
    ),
    "backward_cached_dispatch": dict(
        communication="backward_cached_dispatch",
        computation="shared_expert_backward_and_expert_forward_recompute",
        relation="independent",
        fidelity="shared backward and expert recompute; excludes framework routing/packing overhead",
    ),
    "backward_combine": dict(
        communication="backward_combine", computation="deferred_expert_wgrad", relation="independent"
    ),
}
DIAGNOSTICS = ("recompute_dispatch",)
CASES = ("layer", *DIAGNOSTICS, "all")
REPLAY_OUTPUTS = ("communication_output", "compute_output")
CONTROLS = ("comm_only", "compute_only", "serial", "overlap")
LAYER_MODES = {"serial": False, "parallel": True}
LAYER_OUTPUTS = ("Y", "dX", "expert_dW1", "expert_dW2", "shared_dW1", "shared_dW2")
LAYER_METRICS = (
    "forward_dispatch_window_us",
    "backward_cached_dispatch_window_us",
    "backward_combine_window_us",
    "total_us",
)


def selected_cases(case):
    if case not in CASES:
        raise ValueError(f"Unknown benchmark case: {case}")
    return ("layer", *DIAGNOSTICS) if case == "all" else (case,)


def layer_scope(ep):
    return f"real_NPU_EP{ep}_single_MoE_layer"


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

    def validate(self):
        for field_name in (
            "tokens",
            "hidden",
            "experts",
            "topk",
            "width",
            "shared_width",
            "ep",
            "iterations",
            "repeats",
            "attention_tokens",
            "attention_heads",
            "attention_head_dim",
        ):
            if type(getattr(self, field_name)) is not int or getattr(self, field_name) <= 0:
                raise ValueError(field_name + " must be a positive integer")
        if self.ep not in (4, 16) or self.experts % self.ep or self.topk > self.experts:
            raise ValueError("Require EP4/EP16, divisible expert count and valid topk")
        if type(self.recompute_experts) is not bool:
            raise ValueError("recompute_experts must be boolean")
        if self.compute_vector_cores is not None and (
            type(self.compute_vector_cores) is not int or self.compute_vector_cores < 0
        ):
            raise ValueError("compute_vector_cores must be null or a nonnegative integer")
        if type(self.do_expand) is not bool:
            raise ValueError("do_expand must be boolean")
        if self.api != "v2_elastic" and not self.do_expand:
            raise ValueError("do_expand=False requires V2")
        if (
            type(self.weight_init_std) not in (int, float)
            or not math.isfinite(self.weight_init_std)
            or self.weight_init_std <= 0
        ):
            raise ValueError("weight_init_std must be finite and positive")
        if self.iterations < 2 or self.repeats < 2:
            raise ValueError("At least two iterations and two independent repeats required")
        for field_name in ("warmup", "profile_iterations"):
            if type(getattr(self, field_name)) is not int or getattr(self, field_name) < 0:
                raise ValueError(field_name)
        if self.api not in ("v1_global_clos", "v2_elastic"):
            raise ValueError("Unsupported communication API")
        if type(self.num_sms) is not int or self.num_sms < 0 or self.num_sms % 2:
            raise ValueError("num_sms must be nonnegative and even")
        if self.api == "v2_elastic" and self.num_sms != 0:
            raise ValueError("V2 uses version defaults: set num_sms=0; no shared V1 SMS assumption")
        for key in ("dispatch_num_sms", "combine_num_sms", "reduce_num_sms"):
            value = getattr(self, key)
            if type(value) is not int or value < 0 or value % 2:
                raise ValueError(key + " must be nonnegative and even")
            if self.api != "v2_elastic" and value:
                raise ValueError("Independent communication core controls require V2")
        if not isinstance(self.clamp, (int, float)) or not math.isfinite(self.clamp) or self.clamp < 0:
            raise ValueError("clamp")
        for field_name in ("precision_rtol", "precision_atol"):
            value = getattr(self, field_name)
            if type(value) not in (int, float) or not 0 <= value < 1:
                raise ValueError(field_name + " must be in [0, 1)")
        return self

    def dictionary(self):
        return asdict(self)


def load_config(path):
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(raw) - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError("Unknown configuration fields: " + ", ".join(sorted(unknown)))
    return Config(**raw).validate()


def build_test_plan(config, case="layer"):
    config.validate()
    cases = selected_cases(case)
    plan = dict(
        configuration=config.dictionary(),
        reference_deepep_revision=REFERENCE_DEEPEP_REVISION,
        cases=list(CASES),
        selected_case=case,
        isolated_windows_enabled="recompute_dispatch" in cases,
        windows={},
        gates="frozen; no router parameter gradient coverage",
        interfaces="V1/V2 separate runs and separate baselines",
    )
    if "layer" in cases:
        plan.update(
            scope="single MoE layer with fixed routes and gates",
            windows={name: window for name, window in WINDOWS.items() if name not in DIAGNOSTICS},
            modes={
                mode: dict(
                    overlap_forward_dispatch=parallel,
                    overlap_backward_cached_dispatch=parallel,
                    overlap_backward_combine=parallel,
                )
                for mode, parallel in LAYER_MODES.items()
            },
            metrics=list(LAYER_METRICS),
            correctness=list(LAYER_OUTPUTS),
        )
    if "recompute_dispatch" in cases:
        plan["windows"]["recompute_dispatch"] = WINDOWS["recompute_dispatch"]
        replay = dict(
            scope="isolated dispatch and attention replay",
            modes=list(CONTROLS),
            metrics=["window_us"],
            correctness=list(REPLAY_OUTPUTS),
        )
        if case == "all":
            plan["recompute_dispatch"] = replay
        else:
            plan.update(replay)
    return plan
