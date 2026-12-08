"""Window identities and scheduling contracts; reported overlap never drives work."""

WINDOWS = {
    "A": dict(communication="forward_dispatch", computation="shared_expert_forward", relation="independent"),
    "B": dict(
        communication="forward_combine",
        computation="output_add",
        relation="depends_on_communication",
        fidelity="output-add dependency control; excludes other same-layer computation",
    ),
    "R": dict(
        communication="recompute_dispatch",
        computation="attention_recompute_proxy",
        relation="independent",
        fidelity="isolated eager attention replay; not full checkpoint recomputation",
    ),
    "C": dict(
        communication="backward_cached_dispatch",
        computation="shared_expert_backward_and_expert_forward_recompute",
        relation="independent",
        fidelity="shared backward and expert recompute; excludes framework routing/packing overhead",
    ),
    "D": dict(communication="backward_combine", computation="deferred_expert_wgrad", relation="independent"),
}
DIAGNOSTICS = ("R",)
CONTROLS = ("comm_only", "compute_only", "serial", "overlap")


LAYER_MODES = {"serial": False, "parallel": True}
LAYER_METRICS = ("a_window_us", "c_window_us", "d_window_us", "total_us")


def layer_scope(ep):
    return f"real_NPU_EP{ep}_single_MoE_layer_A_C_D"
