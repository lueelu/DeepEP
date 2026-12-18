"""SwiGLU forward, input gradients and deferred expert weight gradients."""

import torch


class MoEMath:
    def __init__(self, ops=None, pointer=None):
        self.ops = ops
        self.pointer = pointer

    def grouped_matmul(self, x, w, expert_counts):
        if self.ops is not None:
            return self.ops.npu_grouped_matmul(
                [x], [w], group_list=expert_counts, group_type=0, group_list_type=1, split_item=3
            )[0]
        out = []
        offset = 0
        for expert_id, token_count in enumerate(expert_counts.tolist()):
            out.append(x[offset : offset + token_count] @ w[expert_id])
            offset += token_count
        return torch.cat(out, dim=0)

    def wgrad(self, x, output_grad, expert_counts, target):
        if self.pointer is not None:
            self.pointer(x.contiguous(), output_grad.contiguous(), expert_counts, tuple(target.unbind()))
        elif self.ops is not None:
            dw = self.ops.npu_grouped_matmul(
                [x.t()], [output_grad], group_list=expert_counts, group_type=2, group_list_type=1, split_item=3
            )[0]
            target.add_(dw.reshape_as(target))
        else:
            offset = 0
            for expert_id, token_count in enumerate(expert_counts.tolist()):
                target[expert_id].add_(
                    x[offset : offset + token_count].t() @ output_grad[offset : offset + token_count]
                )
                offset += token_count


def swiglu_forward(pre_activation, clamp_limit=0):
    left, right = pre_activation.chunk(2, dim=-1)
    clamped_left = left.clamp(-clamp_limit, clamp_limit) if clamp_limit else left
    clamped_right = right.clamp(-clamp_limit, clamp_limit) if clamp_limit else right
    return torch.nn.functional.silu(clamped_left) * clamped_right, (
        left,
        right,
        clamped_left,
        clamped_right,
        clamp_limit,
    )


def swiglu_backward(dactivation, activation_ctx):
    left, right, clamped_left, clamped_right, clamp_limit = activation_ctx
    # Match the backward of the actual SiLU operation. Expanding the derivative
    # into BF16 sigmoid/multiply/add operations introduces extra rounding steps.
    dleft = torch.ops.aten.silu_backward(dactivation * clamped_right, clamped_left)
    dright = dactivation * torch.nn.functional.silu(clamped_left)
    if clamp_limit:
        dleft = dleft * ((left >= -clamp_limit) & (left <= clamp_limit))
        dright = dright * ((right >= -clamp_limit) & (right <= clamp_limit))
    return torch.cat((dleft, dright), dim=-1)


def expert_forward(math, x, w1, w2, expert_counts, clamp_limit=0):
    pre_activation = math.grouped_matmul(x, w1, expert_counts)
    activation_output, activation_ctx = swiglu_forward(pre_activation, clamp_limit)
    expert_output = math.grouped_matmul(activation_output, w2, expert_counts)
    return expert_output, (x, activation_output, activation_ctx)


def weight_expert_rows(x, gates):
    if x.dtype == torch.bfloat16:
        # FP32 gates promote the product without a separate cast of all expert rows.
        return (x * gates.float()[:, None]).to(x.dtype)
    return x * gates[:, None]


def expert_dgrad(math, dy, gates, w1t, w2t, expert_counts, expert_ctx):
    x, activation_output, activation_ctx = expert_ctx
    dz = weight_expert_rows(dy, gates)
    dactivation = math.grouped_matmul(dz, w2t, expert_counts)
    dpre_activation = swiglu_backward(dactivation, activation_ctx)
    dx = math.grouped_matmul(dpre_activation, w1t, expert_counts)
    return dx, (x, dpre_activation, activation_output, dz)


def expert_wgrad(math, wgrad_ctx, expert_counts, dw1, dw2):
    x, dpre_activation, activation_output, dz = wgrad_ctx
    math.wgrad(activation_output, dz, expert_counts, dw2)
    math.wgrad(x, dpre_activation, expert_counts, dw1)


def shared_forward(x, w1, w2, clamp_limit=0):
    activation_output, activation_ctx = swiglu_forward(x @ w1, clamp_limit)
    return activation_output @ w2, (x, activation_output, activation_ctx)


def shared_backward(dy, w1, w2, shared_ctx):
    x, activation_output, activation_ctx = shared_ctx
    dpre_activation = swiglu_backward(dy @ w2.t(), activation_ctx)
    dx, dw1, dw2 = dpre_activation @ w1.t(), x.t() @ dpre_activation, activation_output.t() @ dy
    if dy.dtype == torch.bfloat16:
        dw1, dw2 = dw1.float(), dw2.float()
    return dx, dw1, dw2


def attention_replay(x, qkv_weight, out_weight, heads):
    """Eager causal attention on saved input, used only by isolated recompute dispatch replay."""
    tokens = x.shape[0]
    q, k, v = (x @ qkv_weight).chunk(3, dim=-1)
    head_dim = q.shape[-1] // heads
    q, k, v = [part.reshape(tokens, heads, head_dim).transpose(0, 1) for part in (q, k, v)]
    scores = (q @ k.transpose(-1, -2)) * head_dim**-0.5
    causal = torch.ones((tokens, tokens), dtype=torch.bool, device=x.device).triu(1)
    probabilities = scores.float().masked_fill(causal, float("-inf")).softmax(dim=-1).to(x.dtype)
    context = (probabilities @ v).transpose(0, 1).reshape(tokens, heads * head_dim)
    return context @ out_weight


def initialize_moe_data(config, rank, device, dtype, all_experts=False):
    """Initialize each expert from its global ID and each shared branch from its rank."""

    def rand(shape, seed, scale=0.1):
        generator = torch.Generator().manual_seed(seed)
        return (torch.randn(shape, generator=generator) * scale).to(device=device, dtype=dtype)

    num_experts = config.experts if all_experts else config.experts // config.ep
    first_expert_id = 0 if all_experts else rank * num_experts
    w1 = torch.stack(
        [
            rand((config.hidden, 2 * config.width), config.seed + 10000 + expert_id, config.weight_init_std)
            for expert_id in range(first_expert_id, first_expert_id + num_experts)
        ]
    )
    w2 = torch.stack(
        [
            rand((config.width, config.hidden), config.seed + 20000 + expert_id, config.weight_init_std)
            for expert_id in range(first_expert_id, first_expert_id + num_experts)
        ]
    )
    sw1 = rand((config.hidden, 2 * config.shared_width), config.seed + 30000 + rank, config.weight_init_std)
    sw2 = rand((config.shared_width, config.hidden), config.seed + 40000 + rank, config.weight_init_std)
    x = rand((config.tokens, config.hidden), config.seed + rank)
    dy = rand((config.tokens, config.hidden), config.seed + 1000 + rank)
    generator = torch.Generator().manual_seed(config.seed + 2000 + rank)
    routes = torch.stack(
        [torch.randperm(config.experts, generator=generator)[: config.topk] for _ in range(config.tokens)]
    ).to(device)
    gates = torch.full(
        (config.tokens, config.topk),
        1 / config.topk,
        device=device,
        dtype=torch.float32 if dtype == torch.bfloat16 else dtype,
    )
    return dict(
        x=x,
        dy=dy,
        routes=routes,
        gates=gates,
        w1=w1,
        w2=w2,
        sw1=sw1,
        sw2=sw2,
        w1t=w1.transpose(1, 2).contiguous(),
        w2t=w2.transpose(1, 2).contiguous(),
    )
