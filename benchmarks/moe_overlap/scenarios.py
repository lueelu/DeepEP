"""Window identities and scheduling contracts; reported overlap never drives work."""

LEGACY_WINDOW_NAMES = {
    "A": "forward_dispatch",
    "B": "forward_combine",
    "R": "recompute_dispatch",
    "C": "backward_cached_dispatch",
    "D": "backward_combine",
}


def window_name(value):
    return LEGACY_WINDOW_NAMES.get(value, value)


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
CONTROLS = ("comm_only", "compute_only", "serial", "overlap")


LAYER_MODES = {"serial": False, "parallel": True}
LAYER_METRICS = (
    "forward_dispatch_window_us",
    "backward_cached_dispatch_window_us",
    "backward_combine_window_us",
    "total_us",
)


def layer_scope(ep):
    return f"real_NPU_EP{ep}_single_MoE_layer"
