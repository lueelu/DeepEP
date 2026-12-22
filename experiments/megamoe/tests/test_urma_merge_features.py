# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""CPU policy tests & live EP4 NPU verification for URMA merge, TensorList, variable BS, and ACLGraph."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import backend as backend_mod
from deep_ep_experimental.megamoe.reference import (
    bf16,
    dequantize_input,
    error_metrics,
    make_weights,
    quantize_input,
    unpack_weight,
)


def _mock_ext():
    def urma_shape_supported(world, experts, max_tokens, topk, hidden, intermediate, is_a8w4, shared):
        if not is_a8w4 or world not in (4, 8, 16) or shared > 1 or topk > 8 or max_tokens > 16384:
            return False
        if experts < 1 or experts > 128 or (world == 16 and experts > 64):
            return False
        if hidden < 256 or hidden > 8192 or hidden % 256 != 0:
            return False
        if intermediate < 256 or intermediate > 16384 or intermediate % 256 != 0:
            return False
        return True

    return SimpleNamespace(urma_shape_supported=urma_shape_supported)


def test_backend_dispatch_ranges_and_fallbacks(monkeypatch):
    monkeypatch.setattr(backend_mod, "_board_supports_udma", lambda: True)
    monkeypatch.delenv("DEEPEP_MEGAMOE_BACKEND", raising=False)
    ext = _mock_ext()

    # Verify Roofline-calibrated minimum BS across representative shapes (EP4, EP8, EP16):
    # model_1 (I=1536, K=8, S=1): EP4 -> 884, EP8 -> 884
    assert backend_mod.urma_min_bs(4, 1536, 8, 1) == 884
    assert backend_mod.urma_min_bs(8, 1536, 8, 1) == 884
    # deepseek_v4_1 (I=2304, K=6, S=1): EP4 -> 1767, EP8 -> 5710
    assert backend_mod.urma_min_bs(4, 2304, 6, 1) == 1767
    assert backend_mod.urma_min_bs(8, 2304, 6, 1) == 5710
    # deepseek_v4_pro (I=3072, K=6, S=0): EP4 -> 2048, EP8 -> 10318
    assert backend_mod.urma_min_bs(4, 3072, 6, 0) == 2048
    assert backend_mod.urma_min_bs(8, 3072, 6, 0) == 10318
    # deepseek_v4_pro_shared1 (I=3072, K=6, S=1): EP4 -> 2356, EP8 -> 18051 (>16384 -> MTE until 1GiB limit)
    assert backend_mod.urma_min_bs(4, 3072, 6, 1) == 2356
    assert backend_mod.urma_min_bs(8, 3072, 6, 1) > backend_mod.URMA_MAX_BS
    # EP16 returns None (conservative MTE unless exceeding MTE bounds/SHMEM)
    assert backend_mod.urma_min_bs(16, 1536, 8, 1) is None

    # Session selection follows Roofline thresholds:
    assert backend_mod.select_session_backend(ext, 4, 352, 4096, 8, 4096, 1536, "fp8xfp4", 1) == "urma"
    assert backend_mod.select_session_backend(ext, 8, 352, 4096, 8, 4096, 1536, "fp8xfp4", 1) == "urma"
    assert backend_mod.select_session_backend(ext, 4, 352, 512, 8, 4096, 1536, "fp8xfp4", 1) == "mte"
    assert backend_mod.select_session_backend(ext, 8, 384, 4096, 6, 7168, 3072, "fp8xfp4", 0) == "mte"
    assert backend_mod.select_session_backend(ext, 8, 384, 8192, 6, 7168, 3072, "fp8xfp4", 1) == "mte"
    assert backend_mod.select_session_backend(ext, 4, 384, 1024, 6, 7168, 3072, "fp8xfp4", 0) == "mte"
    assert backend_mod.select_session_backend(ext, 4, 384, 4096, 6, 7168, 3072, "fp8xfp4", 0) == "urma"

    # Automatic fallbacks at session level (no error raised):
    # 1. fp8xfp8 routed A8W8
    assert backend_mod.select_session_backend(ext, 4, 32, 4096, 8, 4096, 1536, "fp8xfp8", 0) == "mte"
    # 2. num_shared_experts > 1
    assert backend_mod.select_session_backend(ext, 4, 32, 4096, 8, 4096, 1536, "fp8xfp4", 2) == "mte"
    # 3. topk > 8
    assert backend_mod.select_session_backend(ext, 4, 32, 4096, 10, 4096, 1536, "fp8xfp4", 0) == "mte"
    # 4. max_tokens > 16384
    assert backend_mod.select_session_backend(ext, 4, 32, 20000, 8, 4096, 1536, "fp8xfp4", 0) == "mte"
    # 5. hidden / intermediate not 256-aligned (e.g. H=1088, I=384)
    assert backend_mod.select_session_backend(ext, 4, 32, 4096, 8, 1088, 1536, "fp8xfp4", 0) == "mte"
    assert backend_mod.select_session_backend(ext, 4, 32, 4096, 8, 4096, 384, "fp8xfp4", 0) == "mte"
    # 6. world not in {4, 8, 16} (e.g. EP2, EP32)
    assert backend_mod.select_session_backend(ext, 2, 32, 4096, 8, 4096, 1536, "fp8xfp4", 0) == "mte"
    assert backend_mod.select_session_backend(ext, 32, 64, 4096, 8, 4096, 1536, "fp8xfp4", 0) == "mte"

    # Per-call BS dispatch on an EP4 URMA-capable buffer (model_1: min_bs=884):
    torch = pytest.importorskip("torch")
    buf = SimpleNamespace(
        _urma_capable=True,
        _mte_capable=True,
        group=SimpleNamespace(size=lambda: 4),
        num_max_tokens_per_rank=4096,
        intermediate_hidden=1536,
        num_topk=8,
        num_shared_experts=1,
        variable_token_counts=False,
    )
    for bs in (1, 16, 64, 256, 512, 883):
        assert backend_mod.select_call_backend(buf, bs) == "mte"
    for bs in (884, 1024, 4096, 16384):
        assert backend_mod.select_call_backend(buf, bs) == "urma"
    # Shared A8W4 (uint8) and compute_replay fall back to MTE even at BS >= min_bs:
    assert backend_mod.select_call_backend(buf, 1024, shared_dtype=torch.uint8) == "mte"
    assert backend_mod.select_call_backend(buf, 1024, shared_dtype=torch.float8_e4m3fn) == "urma"
    assert backend_mod.select_call_backend(buf, 1024, compute_replay=True) == "mte"

    # EP4 deepseek_v4_pro (I=3072, K=6, S=0: min_bs=2048): BS=512/1024 stay MTE, BS>=2048 go URMA
    buf_ds_ep4 = SimpleNamespace(
        _urma_capable=True,
        _mte_capable=True,
        group=SimpleNamespace(size=lambda: 4),
        num_max_tokens_per_rank=8192,
        intermediate_hidden=3072,
        num_topk=6,
        num_shared_experts=0,
        variable_token_counts=False,
    )
    assert backend_mod.select_call_backend(buf_ds_ep4, 512) == "mte"
    assert backend_mod.select_call_backend(buf_ds_ep4, 1024) == "mte"
    assert backend_mod.select_call_backend(buf_ds_ep4, 2048) == "urma"
    assert backend_mod.select_call_backend(buf_ds_ep4, 4096) == "urma"

    # Variable token counts decides uniformly from num_max_tokens_per_rank so ranks never mismatch:
    buf.variable_token_counts = True
    assert backend_mod.select_call_backend(buf, 64) == "urma"
    assert backend_mod.select_call_backend(buf, 768) == "urma"

    # Piercing overrides:
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "urma")
    assert backend_mod.select_session_backend(ext, 8, 384, 4096, 6, 7168, 3072, "fp8xfp4", 1) == "urma"
    assert backend_mod.select_call_backend(buf, 16) == "urma"
    # Even with DEEPEP_MEGAMOE_BACKEND=urma, unsupported fp8xfp8 or shared uint8 falls back cleanly to MTE:
    assert backend_mod.select_session_backend(ext, 4, 32, 4096, 8, 4096, 1536, "fp8xfp8", 0) == "mte"
    assert backend_mod.select_call_backend(buf, 1024, shared_dtype=torch.uint8) == "mte"

    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    assert backend_mod.select_session_backend(ext, 4, 352, 4096, 8, 4096, 1536, "fp8xfp4", 1) == "mte"
    assert backend_mod.select_call_backend(buf, 1024) == "mte"

    # MTE 1 GiB SHMEM overflow fallback on EP8 deepseek_v4_pro_shared1 in auto mode (while piercing 'mte' stays 'mte'):
    monkeypatch.delenv("DEEPEP_MEGAMOE_BACKEND", raising=False)

    def _mock_buffer_size(world, local_experts, tokens, topk, hidden, req_opt=False, backend="mte", pre_quant=False):
        if backend == "mte" and tokens > 11304:
            raise RuntimeError("MegaMoE legacy SHMEM needs 1119879168 bytes, limit is 1073741824")
        return 512 << 20

    ext.buffer_size = _mock_buffer_size
    assert backend_mod.select_session_backend(ext, 8, 384, 16384, 6, 7168, 3072, "fp8xfp4", 1) == "urma"
    buf_ep8 = SimpleNamespace(
        _urma_capable=True,
        _mte_capable=True,
        _mte_max_tokens=11304,
        group=SimpleNamespace(size=lambda: 8),
        num_max_tokens_per_rank=16384,
        intermediate_hidden=3072,
        num_topk=6,
        num_shared_experts=1,
        variable_token_counts=False,
    )
    assert backend_mod.select_call_backend(buf_ep8, 4096) == "mte"
    assert backend_mod.select_call_backend(buf_ep8, 8192) == "mte"
    assert backend_mod.select_call_backend(buf_ep8, 12288) == "urma"
    assert backend_mod.select_call_backend(buf_ep8, 16384) == "urma"
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    assert backend_mod.select_session_backend(ext, 8, 384, 16384, 6, 7168, 3072, "fp8xfp4", 1) == "mte"
    assert backend_mod.select_call_backend(buf_ep8, 16384) == "mte"

    # UBX board (0x44) auto-selects URMA across all supported EP4/EP8/EP16 and BS<=16384
    # (matching feat/roce-support), while preserving clean MTE fallbacks and explicit override.
    monkeypatch.delenv("DEEPEP_MEGAMOE_BACKEND", raising=False)
    monkeypatch.setattr(backend_mod, "_product_board_id", lambda: 0x44)
    assert backend_mod._board_supports_udma() is True
    assert backend_mod._is_ubx_board() is True
    assert backend_mod.select_session_backend(ext, 4, 384, 128, 6, 5120, 2304, "fp8xfp4", 1) == "urma"
    assert backend_mod.select_session_backend(ext, 8, 384, 512, 6, 5120, 2304, "fp8xfp4", 1) == "urma"
    assert backend_mod.select_session_backend(ext, 8, 384, 4096, 6, 7168, 3072, "fp8xfp4", 1) == "urma"
    assert backend_mod.select_session_backend(ext, 16, 384, 8192, 6, 5120, 2304, "fp8xfp4", 1) == "urma"
    assert backend_mod.select_session_backend(ext, 4, 32, 4096, 8, 4096, 1536, "fp8xfp8", 0) == "mte"
    assert backend_mod.select_call_backend(buf_ep8, 16) == "urma"
    assert backend_mod.select_call_backend(buf_ep8, 1024) == "urma"
    assert backend_mod.select_call_backend(buf_ep8, 4096) == "urma"
    assert backend_mod.select_call_backend(buf_ep8, 8192) == "urma"
    assert backend_mod.select_call_backend(buf_ep8, 1024, shared_dtype=torch.uint8) == "mte"
    assert backend_mod.select_call_backend(buf_ep8, 1024, compute_replay=True) == "mte"
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    assert backend_mod.select_session_backend(ext, 8, 384, 4096, 6, 5120, 2304, "fp8xfp4", 1) == "mte"
    assert backend_mod.select_call_backend(buf_ep8, 1024) == "mte"


def _quantize_deepinfer(x):
    """Exact NumPy model of DeepInferSwiGluQuant's FP32->MXFP8 ceil_pow2(max(amax,1e-4)/448) contract."""
    from deep_ep_experimental.megamoe.reference import fp8_encode

    x = np.ascontiguousarray(x, dtype=np.float32)
    blocks = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    amax = np.abs(blocks).max(axis=-1).astype(np.float32)
    bits = np.maximum(amax.view(np.uint32), np.uint32(0x38D1B717))
    bits = (bits + np.uint32(0x001FFFFF)) & np.uint32(0x7F800000)
    bits = np.minimum(
        (bits.astype(np.int64) - 0x04000000).clip(min=0).astype(np.uint32),
        np.uint32(0x7F000000),
    )
    inv_scale = (np.uint32(0x7F000000) - bits).view(np.float32)
    codes = fp8_encode((blocks * inv_scale[..., None]).reshape(x.shape))
    scales = (bits >> np.uint32(23)).astype(np.uint8)
    return codes, scales


def _expert_forward_ext(x, w1, w2, *, activation_clamp=None, route_weights=None, deepinfer_quant=False):
    first = bf16(x @ w1.T)
    gate, up = np.split(first, 2, axis=-1)
    if activation_clamp is not None:
        gate = np.minimum(gate, activation_clamp)
        up = np.clip(up, -activation_clamp, activation_clamp)
    activated = gate / (1.0 + np.exp(np.clip(-gate, -80.0, 80.0))) * up
    if route_weights is not None:
        activated = activated * np.asarray(route_weights, dtype=np.float32)[:, None]
    if deepinfer_quant:
        quantized = dequantize_input(*_quantize_deepinfer(activated))
    else:
        activated = bf16(activated)
        quantized = dequantize_input(*quantize_input(activated))
    return bf16(quantized @ w2.T)


def _cpu_moe_reference(
    x_deq,
    routes,
    wts,
    all_routed_raw,
    *,
    routed_bits=4,
    shared_raw=None,
    shared_bits=8,
    shared_bf16=None,
    x_bf16_for_shared=None,
    activation_clamp=None,
    route_weight_before_quant=False,
    deepinfer_quant=False,
):
    out = np.zeros_like(x_deq, dtype=np.float32)
    local_e = all_routed_raw[0][0][0].shape[0]
    for r, raw in enumerate(all_routed_raw):
        l1 = unpack_weight(raw[0], weight_bits=routed_bits)
        l2 = unpack_weight(raw[1], weight_bits=routed_bits)
        for le in range(local_e):
            tok, slot = np.where(routes == (r * local_e + le))
            if tok.size:
                if route_weight_before_quant:
                    contrib = _expert_forward_ext(
                        x_deq[tok],
                        l1[le],
                        l2[le],
                        activation_clamp=activation_clamp,
                        route_weights=wts[tok, slot],
                        deepinfer_quant=deepinfer_quant,
                    )
                    np.add.at(out, tok, contrib)
                else:
                    contrib = _expert_forward_ext(x_deq[tok], l1[le], l2[le], activation_clamp=activation_clamp)
                    np.add.at(out, tok, contrib * wts[tok, slot, None])
    if shared_raw is not None:
        sl1 = unpack_weight(shared_raw[0], weight_bits=shared_bits)
        sl2 = unpack_weight(shared_raw[1], weight_bits=shared_bits)
        for s_idx in range(sl1.shape[0]):
            out += _expert_forward_ext(x_deq, sl1[s_idx], sl2[s_idx], activation_clamp=activation_clamp)
    elif shared_bf16 is not None:
        sw1, sw2 = shared_bf16
        xin = x_bf16_for_shared if x_bf16_for_shared is not None else x_deq
        first = xin @ sw1.T
        gate, up = np.split(first, 2, axis=-1)
        if activation_clamp is not None:
            gate = np.minimum(gate, activation_clamp)
            up = np.clip(up, -activation_clamp, activation_clamp)
        act = bf16(gate / (1.0 + np.exp(np.clip(-gate, -80.0, 80.0))) * up)
        out += bf16(act @ sw2.T)
    return bf16(out)


def _live_worker(rank: int, world: int, port: int):
    import torch
    import torch.distributed as dist
    import torch_npu
    from deep_ep_experimental.megamoe import (
        SymmBuffer,
        fp8_fp4_mega_moe,
        prepare_weights_for_mega_moe,
        transform_weights_for_mega_moe,
    )

    torch_npu.npu.set_device(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "auto"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    group = dist.group.WORLD
    device = f"npu:{rank}"

    H, intermediate, E, K = 1024, 256, 16, 4
    local_e = E // world
    seed = 20261205

    def to_dev_pair(pair, *, fp8=False):
        data, scale = pair
        t_data = torch.from_numpy(data).to(device)
        if fp8:
            t_data = t_data.view(torch.float8_e4m3fn)
        return t_data, torch.from_numpy(scale).to(device).view(torch.float8_e8m0fnu)

    def make_inputs(bs, s_offset, allow_mask=False):
        rng = np.random.default_rng(seed + s_offset + rank * 97)
        x_f32 = bf16((rng.standard_normal((bs, H)) * 0.25).astype(np.float32))
        xq, xs = quantize_input(x_f32)
        x_deq = dequantize_input(xq, xs)
        ids = np.array([rng.choice(E, size=K, replace=False) for _ in range(bs)], dtype=np.int32)
        wts = rng.uniform(0.1, 1.0, size=(bs, K)).astype(np.float32)
        if allow_mask and bs >= 4:
            ids[0, :] = -1
            ids[1, -1] = -1
            wts[ids < 0] = 0.0
        row_sum = wts.sum(axis=-1, keepdims=True)
        wts = np.where(row_sum > 0, wts / np.maximum(row_sum, 1e-12), 0.0).astype(np.float32)
        return x_f32, xq, xs, x_deq, ids, wts

    all_routed_raw = [make_weights(local_e, H, intermediate, seed + r) for r in range(world)]
    raw_local = all_routed_raw[rank]
    l1_cont, l2_cont = transform_weights_for_mega_moe(*map(to_dev_pair, raw_local))

    shared_fp8_raw = make_weights(1, H, intermediate, seed + 5000, weight_bits=8)
    sl1_fp8_nz, sl2_fp8_nz = transform_weights_for_mega_moe(
        *(to_dev_pair(p, fp8=True) for p in shared_fp8_raw), shared=True
    )
    sl1_fp8_nd, sl2_fp8_nd = (to_dev_pair(p, fp8=True) for p in shared_fp8_raw)

    shared_fp4_raw = make_weights(1, H, intermediate, seed + 6000, weight_bits=4)
    sl1_fp4_nz, sl2_fp4_nz = transform_weights_for_mega_moe(*map(to_dev_pair, shared_fp4_raw), shared=True)

    rng_bf = np.random.default_rng(seed + 7000)
    sw1_bf_t = torch.from_numpy(
        bf16((rng_bf.standard_normal((2 * intermediate, H)) / np.sqrt(H)).astype(np.float32))
    ).to(device=device, dtype=torch.bfloat16)
    sw2_bf_t = torch.from_numpy(
        bf16((rng_bf.standard_normal((H, intermediate)) / np.sqrt(intermediate)).astype(np.float32))
    ).to(device=device, dtype=torch.bfloat16)
    shared_bf16_np = (sw1_bf_t.float().cpu().numpy(), sw2_bf_t.float().cpu().numpy())

    # -------------------------------------------------------------------------
    # 1 & 2 & 3. Auto BS Dispatch (BS<512 -> MTE, BS>=512 -> URMA), Shared Workspace,
    #            Shared Expert Formats (FP8 NZ, FP8 ND, BF16 ND, FP4 fallback), Clamp
    # -------------------------------------------------------------------------
    buf = SymmBuffer(
        group,
        num_experts=E,
        num_max_tokens_per_rank=1024,
        num_topk=K,
        hidden=H,
        intermediate_hidden=intermediate,
        num_shared_experts=1,
    )
    ws_ptrs = set()
    for bs, expected_backend, sh_kind, sh_args, clamp in [
        (128, "mte_optimized", "fp8_nz", (sl1_fp8_nz, sl2_fp8_nz), None),
        (512, "urma", "fp8_nz", (sl1_fp8_nz, sl2_fp8_nz), None),
        (256, "mte_optimized", "fp8_nz", (sl1_fp8_nz, sl2_fp8_nz), 1.5),
        (512, "urma", "fp8_nd", (sl1_fp8_nd, sl2_fp8_nd), 1.5),
        (512, "urma", "bf16", (sw1_bf_t, sw2_bf_t), 1.5),
        (128, "mte_optimized", "bf16", (sw1_bf_t, sw2_bf_t), 1.5),
        (512, "mte_legacy", "fp4_fallback", (sl1_fp4_nz, sl2_fp4_nz), None),
        (1024, "urma", "fp8_nz", (sl1_fp8_nz, sl2_fp8_nz), None),
    ]:
        x_f32, xq, xs, x_deq, ids, wts = make_inputs(bs, 100 + bs)
        buf.topk_idx[:bs].copy_(torch.from_numpy(ids))
        buf.topk_weights[:bs].copy_(torch.from_numpy(wts))
        x_arg = None
        if sh_kind == "bf16":
            x_arg = torch.from_numpy(x_f32).to(device=device, dtype=torch.bfloat16)
        else:
            buf.x[:bs].copy_(torch.from_numpy(xq).view(torch.float8_e4m3fn))
            buf.x_sf[:bs].copy_(torch.from_numpy(xs).view(torch.float8_e8m0fnu))
        if sh_kind == "bf16" and expected_backend == "urma" and buf._shared_workspace is not None:
            # Actively poison the entire shared workspace (simulating large-BS MTE overwrite)
            # before entering URMA decoupledBf16 to prove zero cross-backend workspace corruption.
            buf._shared_workspace.fill_(0xFF)
            torch_npu.npu.synchronize()
        y = torch.empty((bs, H), dtype=torch.bfloat16, device=device)
        fp8_fp4_mega_moe(
            y,
            l1_cont,
            l2_cont,
            buf,
            shared_l1_weights=sh_args[0],
            shared_l2_weights=sh_args[1],
            activation_clamp=clamp,
            x=x_arg,
        )
        torch_npu.npu.synchronize()
        assert buf.last_launched_backend == expected_backend, (
            f"BS={bs} {sh_kind}: expected {expected_backend}, got {buf.last_launched_backend}"
        )
        ws_ptrs.add(int(buf._plan.workspace_tensor.data_ptr()))
        ref = _cpu_moe_reference(
            x_deq,
            ids,
            wts,
            all_routed_raw,
            shared_raw=shared_fp8_raw
            if sh_kind.startswith("fp8")
            else (shared_fp4_raw if sh_kind == "fp4_fallback" else None),
            shared_bits=4 if sh_kind == "fp4_fallback" else 8,
            shared_bf16=shared_bf16_np if sh_kind == "bf16" else None,
            x_bf16_for_shared=x_f32 if sh_kind == "bf16" else None,
            activation_clamp=clamp,
        )
        m = error_metrics(y.float().cpu().numpy(), ref)
        assert m["relative_rmse"] < 0.025, f"BS={bs} {sh_kind} rel_rmse={m['relative_rmse']}"
    assert len(ws_ptrs) == 1, f"Expected 1 shared workspace across MTE/URMA BS switches, got {len(ws_ptrs)}"
    buf.destroy()
    if rank == 0:
        print(
            "[MERGE_TEST 1/5] BS dispatch, MTE<->URMA switching, shared workspace, shared formats & clamp PASS",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 2b. Session-level Fallbacks (S=2, A8W8 fp8xfp8) + route_weight_before_quant
    # -------------------------------------------------------------------------
    buf_s2 = SymmBuffer(group, E, 512, K, H, intermediate, num_shared_experts=2)
    sh2_raw = make_weights(2, H, intermediate, seed + 8000, weight_bits=8)
    sh2 = transform_weights_for_mega_moe(*(to_dev_pair(p, fp8=True) for p in sh2_raw), shared=True)
    _, xq, xs, x_deq, ids, wts = make_inputs(512, 2200)
    buf_s2.x[:512].copy_(torch.from_numpy(xq).view(torch.float8_e4m3fn))
    buf_s2.x_sf[:512].copy_(torch.from_numpy(xs).view(torch.float8_e8m0fnu))
    buf_s2.topk_idx[:512].copy_(torch.from_numpy(ids))
    buf_s2.topk_weights[:512].copy_(torch.from_numpy(wts))
    y_s2 = torch.empty((512, H), dtype=torch.bfloat16, device=device)
    fp8_fp4_mega_moe(y_s2, l1_cont, l2_cont, buf_s2, shared_l1_weights=sh2[0], shared_l2_weights=sh2[1])
    torch_npu.npu.synchronize()
    assert buf_s2.last_launched_backend == "mte_optimized"
    ref_s2 = _cpu_moe_reference(x_deq, ids, wts, all_routed_raw, shared_raw=sh2_raw, shared_bits=8)
    assert error_metrics(y_s2.float().cpu().numpy(), ref_s2)["relative_rmse"] < 0.02
    buf_s2.destroy()

    all_w8_raw = [make_weights(local_e, H, intermediate, seed + 300 + r, weight_bits=8) for r in range(world)]
    w8_l1, w8_l2 = transform_weights_for_mega_moe(*(to_dev_pair(p, fp8=True) for p in all_w8_raw[rank]))
    buf_w8 = SymmBuffer(group, E, 512, K, H, intermediate, mma_type="fp8xfp8")
    buf_w8.x[:512].copy_(torch.from_numpy(xq).view(torch.float8_e4m3fn))
    buf_w8.x_sf[:512].copy_(torch.from_numpy(xs).view(torch.float8_e8m0fnu))
    buf_w8.topk_idx[:512].copy_(torch.from_numpy(ids))
    buf_w8.topk_weights[:512].copy_(torch.from_numpy(wts))
    y_w8 = torch.empty((512, H), dtype=torch.bfloat16, device=device)
    fp8_fp4_mega_moe(y_w8, w8_l1, w8_l2, buf_w8)
    torch_npu.npu.synchronize()
    assert buf_w8.last_launched_backend == "mte_optimized"
    ref_w8 = _cpu_moe_reference(x_deq, ids, wts, all_w8_raw, routed_bits=8)
    assert error_metrics(y_w8.float().cpu().numpy(), ref_w8)["relative_rmse"] < 0.02
    buf_w8.destroy()

    buf_pre = SymmBuffer(group, E, 512, K, H, intermediate, route_weight_before_quant=True)
    for bs_pre, exp_b in ((128, "mte_optimized"), (512, "urma")):
        _, xq_p, xs_p, x_deq_p, ids_p, wts_p = make_inputs(bs_pre, 2600 + bs_pre)
        buf_pre.x[:bs_pre].copy_(torch.from_numpy(xq_p).view(torch.float8_e4m3fn))
        buf_pre.x_sf[:bs_pre].copy_(torch.from_numpy(xs_p).view(torch.float8_e8m0fnu))
        buf_pre.topk_idx[:bs_pre].copy_(torch.from_numpy(ids_p))
        buf_pre.topk_weights[:bs_pre].copy_(torch.from_numpy(wts_p))
        y_pre = torch.empty((bs_pre, H), dtype=torch.bfloat16, device=device)
        fp8_fp4_mega_moe(y_pre, l1_cont, l2_cont, buf_pre)
        torch_npu.npu.synchronize()
        assert buf_pre.last_launched_backend == exp_b
        ref_pre = _cpu_moe_reference(
            x_deq_p,
            ids_p,
            wts_p,
            all_routed_raw,
            route_weight_before_quant=True,
            deepinfer_quant=(exp_b == "mte_optimized"),
        )
        m_pre = error_metrics(y_pre.float().cpu().numpy(), ref_pre)
        assert m_pre["relative_rmse"] < 0.02, f"BS={bs_pre} {exp_b} pre-quant rel_rmse={m_pre['relative_rmse']}"
    dist.barrier()
    buf_pre.destroy()
    if rank == 0:
        print("[MERGE_TEST 2/5] S=2 fallback, A8W8 fallback & route_weight_before_quant (MTE + URMA) PASS", flush=True)

    # -------------------------------------------------------------------------
    # 3. Per-Rank Variable BS (variable_token_counts=True) on URMA
    # -------------------------------------------------------------------------
    rank_bs_list = [64, 320, 512, 768]
    my_bs = rank_bs_list[rank]
    buf_var = SymmBuffer(group, E, 1024, K, H, intermediate, num_shared_experts=1, variable_token_counts=True)
    _, xq_v, xs_v, x_deq_v, ids_v, wts_v = make_inputs(my_bs, 3300, allow_mask=True)
    buf_var.x[:my_bs].copy_(torch.from_numpy(xq_v).view(torch.float8_e4m3fn))
    buf_var.x_sf[:my_bs].copy_(torch.from_numpy(xs_v).view(torch.float8_e8m0fnu))
    buf_var.topk_idx[:my_bs].copy_(torch.from_numpy(ids_v))
    buf_var.topk_weights[:my_bs].copy_(torch.from_numpy(wts_v))
    buf_var.validate_inputs(my_bs)

    all_x_deq = [None] * world
    all_ids_v = [None] * world
    all_wts_v = [None] * world
    dist.all_gather_object(all_x_deq, x_deq_v)
    dist.all_gather_object(all_ids_v, ids_v)
    dist.all_gather_object(all_wts_v, wts_v)

    y_var = torch.empty((my_bs, H), dtype=torch.bfloat16, device=device)
    stats_var = torch.zeros((local_e,), dtype=torch.int32, device=device)
    outs_var = []
    for _ in range(3):
        stats_var.zero_()
        fp8_fp4_mega_moe(
            y_var,
            l1_cont,
            l2_cont,
            buf_var,
            shared_l1_weights=sl1_fp8_nz,
            shared_l2_weights=sl2_fp8_nz,
            cumulative_local_expert_recv_stats=stats_var,
        )
        torch_npu.npu.synchronize()
        assert buf_var.last_launched_backend == "urma"
        outs_var.append(y_var.clone())
    assert torch.equal(outs_var[0], outs_var[1]) and torch.equal(outs_var[0], outs_var[2])
    ref_var = _cpu_moe_reference(x_deq_v, ids_v, wts_v, all_routed_raw, shared_raw=shared_fp8_raw, shared_bits=8)
    assert error_metrics(y_var.float().cpu().numpy(), ref_var)["relative_rmse"] < 0.02
    exp_counts_var = np.zeros((local_e,), dtype=np.int32)
    for r_ids in all_ids_v:
        for le in range(local_e):
            exp_counts_var[le] += int(np.sum(r_ids == (rank * local_e + le)))
    assert np.array_equal(stats_var.cpu().numpy(), exp_counts_var)
    buf_var.destroy()
    if rank == 0:
        print(f"[MERGE_TEST 3/5] Per-rank variable BS {rank_bs_list} on URMA PASS", flush=True)

    # -------------------------------------------------------------------------
    # 4 & 5. TensorList (MTE + URMA) AND Production Multi-BS ACLGraph Capture/Replay
    # -------------------------------------------------------------------------
    l1_list = [(to_dev_pair(raw_local[0])[0][e], to_dev_pair(raw_local[0])[1][e]) for e in range(local_e)]
    l2_list = [(to_dev_pair(raw_local[1])[0][e], to_dev_pair(raw_local[1])[1][e]) for e in range(local_e)]
    routed_tl = prepare_weights_for_mega_moe(l1_list, l2_list)

    sh_l1_list = [(to_dev_pair(shared_fp8_raw[0], fp8=True)[0][0], to_dev_pair(shared_fp8_raw[0], fp8=True)[1][0])]
    sh_l2_list = [(to_dev_pair(shared_fp8_raw[1], fp8=True)[0][0], to_dev_pair(shared_fp8_raw[1], fp8=True)[1][0])]
    shared_tl = prepare_weights_for_mega_moe(sh_l1_list, sh_l2_list, shared=True)

    buf_g = SymmBuffer(group, E, 1024, K, H, intermediate, num_shared_experts=1)

    # Eager TensorList check against contiguous weights on MTE_optimized (128), MTE_legacy (128+fp4 shared), and URMA (512, 768)
    for bs_tl, exp_b, sh_pair_cont, sh_pair_tl in [
        (128, "mte_optimized", (sl1_fp8_nz, sl2_fp8_nz), (shared_tl.l1, shared_tl.l2)),
        (128, "mte_legacy", (sl1_fp4_nz, sl2_fp4_nz), (sl1_fp4_nz, sl2_fp4_nz)),
        (512, "urma", (sl1_fp8_nz, sl2_fp8_nz), (shared_tl.l1, shared_tl.l2)),
        (768, "urma", (sl1_fp8_nz, sl2_fp8_nz), (shared_tl.l1, shared_tl.l2)),
    ]:
        _, xq_t, xs_t, _, ids_t, wts_t = make_inputs(bs_tl, 4400 + bs_tl)
        buf_g.x[:bs_tl].copy_(torch.from_numpy(xq_t).view(torch.float8_e4m3fn))
        buf_g.x_sf[:bs_tl].copy_(torch.from_numpy(xs_t).view(torch.float8_e8m0fnu))
        buf_g.topk_idx[:bs_tl].copy_(torch.from_numpy(ids_t))
        buf_g.topk_weights[:bs_tl].copy_(torch.from_numpy(wts_t))
        y_c = torch.empty((bs_tl, H), dtype=torch.bfloat16, device=device)
        y_tl = torch.empty((bs_tl, H), dtype=torch.bfloat16, device=device)
        fp8_fp4_mega_moe(
            y_c, l1_cont, l2_cont, buf_g, shared_l1_weights=sh_pair_cont[0], shared_l2_weights=sh_pair_cont[1]
        )
        fp8_fp4_mega_moe(
            y_tl, routed_tl.l1, routed_tl.l2, buf_g, shared_l1_weights=sh_pair_tl[0], shared_l2_weights=sh_pair_tl[1]
        )
        torch_npu.npu.synchronize()
        assert buf_g.last_launched_backend == exp_b
        diff_m = error_metrics(y_tl.float().cpu().numpy(), y_c.float().cpu().numpy())
        assert diff_m["relative_rmse"] < 1e-4, f"TensorList vs Contiguous mismatch at BS={bs_tl}: {diff_m}"

    if rank == 0:
        print("[MERGE_TEST 4/5] TensorList on MTE (optimized + legacy) & URMA exact match PASS", flush=True)

    # Capture multi-BS NPUGraphs (BS=128 MTE + BS=512 URMA + BS=768 URMA) on ONE SymmBuffer with TensorList
    graphs = {}
    graph_outs = {}
    graph_ws_ptrs = set()
    capture_stream = torch.npu.Stream(device=device)
    for bs_cap in (128, 512, 768):
        buf_g.prepare(bs_cap)
        graph_ws_ptrs.add(int(buf_g._plan.workspace_tensor.data_ptr()))
        y_cap = torch.zeros((bs_cap, H), dtype=torch.bfloat16, device=device)
        # Prime eager once before capture
        fp8_fp4_mega_moe(
            y_cap, routed_tl.l1, routed_tl.l2, buf_g, shared_l1_weights=shared_tl.l1, shared_l2_weights=shared_tl.l2
        )
        torch_npu.npu.synchronize()
        dist.barrier()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=capture_stream):
            fp8_fp4_mega_moe(
                y_cap, routed_tl.l1, routed_tl.l2, buf_g, shared_l1_weights=shared_tl.l1, shared_l2_weights=shared_tl.l2
            )
        torch_npu.npu.synchronize()
        dist.barrier()
        graphs[bs_cap] = g
        graph_outs[bs_cap] = y_cap

    assert len(graph_ws_ptrs) == 1, f"All captured graphs must share ONE workspace, got {len(graph_ws_ptrs)}"

    # Interleaved multi-round replay across BS=512 (URMA) -> BS=128 (MTE) -> BS=768 (URMA) -> BS=512 (URMA)
    # mutating inputs in-place before each replay to verify zero stale state & device-side monotonic epoch!
    for round_idx, bs_rep in enumerate((512, 128, 768, 512, 128, 512)):
        _, xq_r, xs_r, x_deq_r, ids_r, wts_r = make_inputs(bs_rep, 6000 + round_idx * 31)
        buf_g.x[:bs_rep].copy_(torch.from_numpy(xq_r).view(torch.float8_e4m3fn))
        buf_g.x_sf[:bs_rep].copy_(torch.from_numpy(xs_r).view(torch.float8_e8m0fnu))
        buf_g.topk_idx[:bs_rep].copy_(torch.from_numpy(ids_r))
        buf_g.topk_weights[:bs_rep].copy_(torch.from_numpy(wts_r))
        graph_outs[bs_rep].zero_()
        torch_npu.npu.synchronize()
        dist.barrier()

        graphs[bs_rep].replay()
        torch_npu.npu.synchronize()
        dist.barrier()

        ref_r = _cpu_moe_reference(x_deq_r, ids_r, wts_r, all_routed_raw, shared_raw=shared_fp8_raw, shared_bits=8)
        m_rep = error_metrics(graph_outs[bs_rep].float().cpu().numpy(), ref_r)
        assert m_rep["relative_rmse"] < 0.02, f"NPUGraph replay round={round_idx} BS={bs_rep} failed accuracy: {m_rep}"

    del graphs, graph_outs
    buf_g.destroy()
    if rank == 0:
        print("[MERGE_TEST 5/5] Multi-BS NPUGraph capture & interleaved MTE<->URMA replay PASS", flush=True)

    dist.destroy_process_group()


def test_urma_merge_features_live_ep4():
    if os.environ.get("DEEPEP_RUN_NPU_MERGE_TEST") != "1":
        pytest.skip("Set DEEPEP_RUN_NPU_MERGE_TEST=1 with 4 NPUs to run live EP4 merge verification")
    import torch.multiprocessing as mp

    os.environ.setdefault("DEEPEP_SHMEM_ENDPOINT", "tcp://127.0.0.1:29631")
    mp.spawn(_live_worker, args=(4, 29632), nprocs=4, join=True)


if __name__ == "__main__":
    import torch.multiprocessing as mp

    os.environ.setdefault("DEEPEP_SHMEM_ENDPOINT", "tcp://127.0.0.1:29631")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 29632
    mp.spawn(_live_worker, args=(4, port), nprocs=4, join=True)
