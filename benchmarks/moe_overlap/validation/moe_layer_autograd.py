"""Full MoE layer outputs and gradients from PyTorch autograd."""

import torch


def compute_moe_layer_autograd_reference(data, limit=0):
    """Independent route-by-expert graph: no adapter, no manual dgrad/wgrad code."""
    x, w1, w2, sw1, sw2 = [data[k].detach().clone().requires_grad_() for k in ("x", "w1", "w2", "sw1", "sw2")]
    routes, gates = data["routes"], data["gates"]
    y = torch.zeros_like(x)
    for expert_id in range(w1.shape[0]):
        rows, slots = torch.nonzero(routes == expert_id, as_tuple=True)
        pre_activation = x[rows] @ w1[expert_id]
        left, right = pre_activation.chunk(2, dim=-1)
        if limit:
            left, right = left.clamp(-limit, limit), right.clamp(-limit, limit)
        expert_output = (torch.nn.functional.silu(left) * right) @ w2[expert_id]
        y = y.index_add(0, rows, expert_output * gates[rows, slots, None])
    left, right = (x @ sw1).chunk(2, dim=-1)
    if limit:
        left, right = left.clamp(-limit, limit), right.clamp(-limit, limit)
    y = y + (torch.nn.functional.silu(left) * right) @ sw2
    dx, expert_dw1, expert_dw2, shared_dw1, shared_dw2 = torch.autograd.grad(
        (y * data["dy"]).sum(), (x, w1, w2, sw1, sw2)
    )
    return dict(Y=y, dX=dx, expert_dW1=expert_dw1, expert_dW2=expert_dw2, shared_dW1=shared_dw1, shared_dW2=shared_dw2)
