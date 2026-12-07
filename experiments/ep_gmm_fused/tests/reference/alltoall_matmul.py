# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Independent CPU AllToAll + FP32 MatMul reference, including MXFP8 scales."""


def tensor_and_scale(torch, rows, columns, seed, quantized):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randint(-8, 9, (rows, columns), generator=generator).float() / 8
    if not quantized:
        tensor = values.to(torch.bfloat16)
        return tensor, None, tensor.float()
    tensor = values.to(torch.float8_e4m3fn)
    exponents = torch.randint(-2, 3, (rows, columns // 32), generator=generator)
    scale = (exponents + 127).to(torch.uint8).reshape(rows, columns // 64, 2).view(torch.float8_e8m0fnu)
    decoded = tensor.float() * torch.pow(2.0, exponents.float()).repeat_interleave(32, dim=1)
    return tensor, scale, decoded


def make_inputs(torch, case, rank, device):
    quantized = case.dtype == "mxfp8"
    local_k = case.k // case.ep_size
    a, a_scale, _ = tensor_and_scale(torch, case.ep_size * case.m, local_k, case.seed + rank, quantized)
    b, b_scale, decoded_b = tensor_and_scale(torch, case.n, case.k, case.seed + 1000 + rank, quantized)
    expected = torch.zeros((case.m, case.n), dtype=torch.float32)
    for source in range(case.ep_size):
        _, _, decoded_a = tensor_and_scale(torch, case.ep_size * case.m, local_k, case.seed + source, quantized)
        expected.add_(
            decoded_a[rank * case.m : (rank + 1) * case.m] @ decoded_b[:, source * local_k : (source + 1) * local_k].T
        )
    inputs = tuple(tensor.to(device) if tensor is not None else None for tensor in (a, b, a_scale, b_scale))
    return inputs, expected.to(torch.bfloat16)
