# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""EP4 NPU accuracy & edge-case tests for URMA topk_idx == -1 route masking."""

import os
import sys

import numpy as np
import pytest

from deep_ep_experimental.megamoe.reference import (
    FP4,
    dequantize_input,
    error_metrics,
    expert_forward,
    fp8_encode,
    local_reference,
    make_weights,
    quantize_input,
    unpack_weight,
)


def _fp4_to_fp8(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    values = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.float32)
    values[..., ::2] = FP4[packed & 15]
    values[..., 1::2] = FP4[packed >> 4]
    return fp8_encode(values)


def _np_bf16(arr: np.ndarray):
    import torch

    u32 = arr.astype(np.float32).view(np.uint32)
    return torch.from_numpy(((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)).view(torch.bfloat16)


def _shared_bf16_reference(x_bf16_f32: np.ndarray, sw1: np.ndarray, sw2: np.ndarray) -> np.ndarray:
    """Reference for A16W16 BF16 shared expert (no MXFP8 intermediate quantization)."""
    first = x_bf16_f32 @ sw1.T
    gate, up = np.split(first, 2, axis=-1)
    act = gate / (1.0 + np.exp(np.clip(-gate, -80, 80))) * up
    return act @ sw2.T


def _cpu_golden_rank(
    x_fp32,
    topk_idx,
    topk_w,
    all_raw_routed,
    shared_raw=None,
    shared_bf16=None,
):
    """Compute exact CPU reference for one rank, naturally skipping topk_idx == -1."""
    out = np.zeros_like(x_fp32, dtype=np.float32)
    local_e = all_raw_routed[0][0][0].shape[0]
    for r, raw in enumerate(all_raw_routed):
        l1 = unpack_weight(raw[0])
        l2 = unpack_weight(raw[1])
        out += local_reference(x_fp32, topk_idx, topk_w, l1, l2, r * local_e)
    if shared_raw is not None:
        sl1 = unpack_weight(shared_raw[0])[0]
        sl2 = unpack_weight(shared_raw[1])[0]
        out += expert_forward(x_fp32, sl1, sl2)
    elif shared_bf16 is not None:
        x_sh, sw1, sw2 = shared_bf16
        out += _shared_bf16_reference(x_sh, sw1, sw2)
    return out


def _make_masked_routes(bs: int, topk: int, num_experts: int, seed: int, mode: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.empty((bs, topk), dtype=np.int64)
    for t in range(bs):
        idx[t] = rng.choice(num_experts, size=topk, replace=False)
    if mode == "none":
        return idx
    if mode == "all_masked":
        idx.fill(-1)
        return idx
    if mode == "mixed":
        mask = rng.random((bs, topk)) < 0.35
        idx[mask] = -1
        if bs >= 8:
            idx[0, :] = -1
            idx[1, 0] = -1
            if topk >= 2:
                idx[1, 1:] = rng.choice(num_experts, size=topk - 1, replace=False)
                idx[2, :-1] = rng.choice(num_experts, size=topk - 1, replace=False)
                idx[2, -1] = -1
            idx[3, :] = -1
            idx[4, :] = rng.choice(num_experts, size=topk, replace=False)
            idx[5, ::2] = -1
        return idx
    raise ValueError(f"Unknown route mask mode: {mode}")


def _worker(rank: int, world: int, port: int):
    import torch
    import torch.distributed as dist
    import torch_npu
    from deep_ep_experimental.megamoe import SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe

    torch_npu.npu.set_device(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    group = dist.group.WORLD
    device = f"npu:{rank}"

    BS, H, intermediate, E, K = 64, 1024, 256, 16, 4
    local_e = E // world
    seed = 20261202

    all_raw = [make_weights(local_e, H, intermediate, seed + r) for r in range(world)]
    raw = all_raw[rank]

    def to_dev_pair(pair, fp8=False):
        data, scale = pair
        if fp8:
            data = torch.from_numpy(_fp4_to_fp8(data)).to(device).view(torch.float8_e4m3fn)
        else:
            data = torch.from_numpy(data).to(device)
        return (data, torch.from_numpy(scale).to(device).view(torch.float8_e8m0fnu))

    l1, l2 = transform_weights_for_mega_moe(*tuple(to_dev_pair(p, False) for p in raw))

    def run_scenario(name, *, shared_mode: str, id_dtype, rank_modes: list[str], prime_unmasked: bool):
        num_shared = 0 if shared_mode == "none" else 1
        buf = SymmBuffer(
            group,
            num_experts=E,
            num_max_tokens_per_rank=BS,
            num_topk=K,
            hidden=H,
            intermediate_hidden=intermediate,
            num_shared_experts=num_shared,
        )
        shared_raw = None
        shared_bf16_np = None
        shared_kwargs = {}
        x_bf16_arg = None

        rng_x = np.random.default_rng(seed + 500 + rank)
        x_np = rng_x.standard_normal((BS, H)).astype(np.float32) * 0.25
        xq, xs = quantize_input(x_np)
        x_deq = dequantize_input(xq, xs)

        if shared_mode in ("fp8_nz", "fp8_nd"):
            shared_raw = make_weights(1, H, intermediate, seed + 100000)
            sp = tuple(to_dev_pair(p, True) for p in shared_raw)
            if shared_mode == "fp8_nz":
                sl1, sl2 = transform_weights_for_mega_moe(*sp, shared=True)
            else:
                sl1, sl2 = sp
            shared_kwargs = dict(shared_l1_weights=sl1, shared_l2_weights=sl2)
            buf.x[:BS].copy_(torch.from_numpy(xq).view(torch.float8_e4m3fn))
            buf.x_sf[:BS].copy_(torch.from_numpy(xs).view(torch.float8_e8m0fnu))
        elif shared_mode == "bf16":
            rng_s = np.random.default_rng(seed + 200000)
            sw1_f = rng_s.standard_normal((2 * intermediate, H)).astype(np.float32) * (1.0 / np.sqrt(H))
            sw2_f = rng_s.standard_normal((H, intermediate)).astype(np.float32) * (1.0 / np.sqrt(intermediate))
            sw1_t = _np_bf16(sw1_f).to(device).contiguous()
            sw2_t = _np_bf16(sw2_f).to(device).contiguous()
            shared_bf16_np = (sw1_t.float().cpu().numpy(), sw2_t.float().cpu().numpy())
            sl1, sl2 = transform_weights_for_mega_moe(sw1_t, sw2_t, shared=True)
            shared_kwargs = dict(shared_l1_weights=sl1, shared_l2_weights=sl2)
            x_bf16_arg = _np_bf16(x_np).to(device).contiguous()
            xq_b, xs_b = quantize_input(x_bf16_arg.float().cpu().numpy())
            x_deq = dequantize_input(xq_b, xs_b)
        else:
            buf.x[:BS].copy_(torch.from_numpy(xq).view(torch.float8_e4m3fn))
            buf.x_sf[:BS].copy_(torch.from_numpy(xs).view(torch.float8_e8m0fnu))

        rng_w = np.random.default_rng(seed + 900 + rank)
        wts = rng_w.uniform(0.1, 1.0, size=(BS, K)).astype(np.float32)
        wts /= wts.sum(axis=-1, keepdims=True)
        buf.topk_weights[:BS].copy_(torch.from_numpy(wts))
        y = torch.empty((BS, H), dtype=torch.bfloat16, device=device)

        if prime_unmasked:
            unmasked = _make_masked_routes(BS, K, E, seed + 10 + rank, "none")
            buf.topk_idx = torch.from_numpy(unmasked).to(device=device, dtype=id_dtype)
            fp8_fp4_mega_moe(y, l1, l2, buf, x=x_bf16_arg, **shared_kwargs)
            torch_npu.npu.synchronize()
            assert buf.last_launched_backend == "urma", f"Expected urma, got {buf.last_launched_backend}"

        routes = _make_masked_routes(BS, K, E, seed + 100 + rank, rank_modes[rank])
        buf.topk_idx = torch.from_numpy(routes).to(device=device, dtype=id_dtype)

        outs = []
        stats = torch.zeros((local_e,), dtype=torch.int32, device=device)
        for _ in range(3):
            stats.zero_()
            fp8_fp4_mega_moe(
                y,
                l1,
                l2,
                buf,
                x=x_bf16_arg,
                cumulative_local_expert_recv_stats=stats,
                **shared_kwargs,
            )
            torch_npu.npu.synchronize()
            assert buf.last_launched_backend == "urma", f"Expected urma, got {buf.last_launched_backend}"
            outs.append(y.clone())

        exact = torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
        assert exact, f"[{name}] rank {rank}: 3-epoch determinism failed!"

        got = outs[0].float().cpu().numpy()
        assert np.isfinite(got).all(), f"[{name}] rank {rank}: non-finite output!"

        all_masked_rows = np.where((routes == -1).all(axis=-1))[0]
        if shared_mode == "none" and all_masked_rows.size > 0:
            max_zero_err = float(np.abs(got[all_masked_rows]).max())
            assert max_zero_err == 0.0, f"[{name}] rank {rank}: all-masked S=0 row not zero ({max_zero_err})!"

        # Check CPU golden on every rank via unified reference entry
        shared_bf16_input = (
            (x_bf16_arg.float().cpu().numpy(), shared_bf16_np[0], shared_bf16_np[1]) if shared_mode == "bf16" else None
        )
        ref = _cpu_golden_rank(x_deq, routes, wts, all_raw, shared_raw=shared_raw, shared_bf16=shared_bf16_input)

        metrics = error_metrics(got, ref)
        if float(np.abs(ref).max()) == 0.0:
            assert metrics["max_abs"] == 0.0, (
                f"[{name}] rank {rank}: expected exact 0, got max_abs={metrics['max_abs']}"
            )
            rel_rmse = 0.0
        else:
            rel_rmse = metrics["relative_rmse"]
            assert rel_rmse < 0.02, f"[{name}] rank {rank}: rel_rmse={rel_rmse:.6f} >= 0.02!"

        all_routes = [None] * world
        dist.all_gather_object(all_routes, routes)
        expected_counts = np.zeros((local_e,), dtype=np.int32)
        for r_idx in all_routes:
            for le in range(local_e):
                expected_counts[le] += int(np.sum(r_idx == (rank * local_e + le)))
        got_counts = stats.cpu().numpy()
        assert np.array_equal(got_counts, expected_counts), (
            f"[{name}] rank {rank}: expert_tokens mismatch got={got_counts} expected={expected_counts}"
        )

        all_rmse = [None] * world
        dist.all_gather_object(all_rmse, rel_rmse)
        if rank == 0:
            print(
                f"[URMA_MASK {name:32s}] 3ep_exact=OK | counts=OK | max_rel_rmse={max(all_rmse):.6f} | PASS",
                flush=True,
            )

        buf.destroy()

    run_scenario(
        "S0_fp8_int32_mixed_stale",
        shared_mode="none",
        id_dtype=torch.int32,
        rank_modes=["mixed"] * world,
        prime_unmasked=True,
    )
    run_scenario(
        "S1_fp8nz_int64_mixed_stale",
        shared_mode="fp8_nz",
        id_dtype=torch.int64,
        rank_modes=["mixed"] * world,
        prime_unmasked=True,
    )
    run_scenario(
        "S1_fp8nd_int32_mixed_stale",
        shared_mode="fp8_nd",
        id_dtype=torch.int32,
        rank_modes=["mixed"] * world,
        prime_unmasked=True,
    )
    run_scenario(
        "S1_bf16_int32_mixed_stale",
        shared_mode="bf16",
        id_dtype=torch.int32,
        rank_modes=["mixed"] * world,
        prime_unmasked=True,
    )
    run_scenario(
        "S0_rank0_all_masked",
        shared_mode="none",
        id_dtype=torch.int32,
        rank_modes=["all_masked", "mixed", "mixed", "mixed"],
        prime_unmasked=True,
    )
    run_scenario(
        "S1_rank0_all_masked",
        shared_mode="fp8_nz",
        id_dtype=torch.int64,
        rank_modes=["all_masked", "mixed", "mixed", "mixed"],
        prime_unmasked=True,
    )
    run_scenario(
        "S0_global_all_masked",
        shared_mode="none",
        id_dtype=torch.int32,
        rank_modes=["all_masked"] * world,
        prime_unmasked=True,
    )
    run_scenario(
        "S1_global_all_masked",
        shared_mode="fp8_nz",
        id_dtype=torch.int32,
        rank_modes=["all_masked"] * world,
        prime_unmasked=True,
    )

    dist.destroy_process_group()


def test_urma_topk_mask_ep4():
    if os.environ.get("DEEPEP_RUN_NPU_MASK_TEST") != "1":
        pytest.skip("Set DEEPEP_RUN_NPU_MASK_TEST=1 with 4 NPUs to run live EP4 URMA mask accuracy test")
    import torch.multiprocessing as mp

    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "urma"
    os.environ.setdefault("DEEPEP_SHMEM_ENDPOINT", "tcp://127.0.0.1:29611")
    mp.spawn(_worker, args=(4, 29612), nprocs=4, join=True)


if __name__ == "__main__":
    import torch.multiprocessing as mp

    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "urma"
    os.environ.setdefault("DEEPEP_SHMEM_ENDPOINT", "tcp://127.0.0.1:29611")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 29612
    mp.spawn(_worker, args=(4, port), nprocs=4, join=True)
