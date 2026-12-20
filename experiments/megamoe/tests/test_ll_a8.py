"""CPU checks of the EP64 LL byte layout, input window and warmup cache."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deep_ep_experimental.megamoe import api, ll_a8

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="requires E8M0 storage")


@pytest.mark.parametrize("k,gate_up", [(5120, True), (2304, False)])
def test_ll_packed_bytes_and_exponents(k, gate_up):
    # Represent the tensor after casting NZ back to ND on the device.
    rng = torch.Generator().manual_seed(203)
    raw = torch.randint(256, (2, 512, k // 2), dtype=torch.uint8, generator=rng)
    exps = torch.randint(249, (2, 512, k // 64, 2), dtype=torch.uint8, generator=rng)
    exps[:, :3] = torch.tensor([0, 248, 255], dtype=torch.uint8).reshape(1, 3, 1, 1)
    nd, scale = raw, exps
    if gate_up:
        nd, scale = api._interleave_gate_up_128(raw), api._interleave_gate_up_128(exps)
    tiled = api._tilepack_fp4_for_nz_cast(nd)
    blocked = api._pack_weight_scale_blocks(scale.view(torch.float8_e8m0fnu))
    w, sf = ll_a8._pack_routed(tiled, blocked)
    assert w.is_contiguous() and sf.is_contiguous()
    # Check each logical strip independently, including the final partial K512 tile.
    order = torch.arange(512).reshape(2, 2, 128).transpose(0, 1).reshape(-1) if gate_up else torch.arange(512)
    expected_w = raw.index_select(1, order).reshape(2, 2, 256, k // 32, 16)
    assert torch.equal(w.transpose(2, 3), expected_w)
    expected_sf = (exps.int() + 6).clamp_max(255).byte().index_select(1, order)
    assert torch.equal(
        sf.view(torch.uint8).reshape(2, 2, k // 64, 256, 2).transpose(2, 3), expected_sf.reshape(2, 2, 256, k // 64, 2)
    )
    blocked.view(torch.uint8)[0, 0, 1, 0] = 249
    with pytest.raises(ValueError, match="exponents"):
        ll_a8._pack_routed(tiled, blocked)


@pytest.mark.parametrize("gate_up", [True, False])
def test_ll_native_a4_packed_bytes_and_exponents(gate_up):
    from deep_ep_experimental.megamoe.ht_a4 import _pack

    rng = torch.Generator().manual_seed(204)
    raw = torch.randint(256, (7, 512, 128), dtype=torch.uint8, generator=rng)
    exps = torch.randint(256, (7, 512, 4, 2), dtype=torch.uint8, generator=rng)
    exps[:, :3] = torch.tensor([0, 249, 255], dtype=torch.uint8).reshape(1, 3, 1, 1)
    w, sf = _pack(raw, exps.view(torch.float8_e8m0fnu), gate_up)
    order = torch.arange(512).reshape(2, 2, 128).transpose(0, 1).reshape(-1) if gate_up else torch.arange(512)
    assert torch.equal(w.transpose(2, 3), raw.index_select(1, order).reshape(7, 2, 256, 4, 32))
    assert torch.equal(
        sf.view(torch.uint8).reshape(7, 2, 4, 256, 2).transpose(2, 3),
        exps.index_select(1, order).reshape(7, 2, 256, 4, 2),
    )


@pytest.mark.parametrize("local", [6, 7])
def test_ll_native_a4_projections(local):
    device = torch.device("meta")
    weights = []
    expected = []
    for shared in (False, True):
        experts = 1 if shared else local
        for n, k in ((4608, 5120), (5120, 2304)):
            width = k if shared else k // 2
            weights.append(
                torch.empty((experts, n, width), device=device, dtype=torch.float8_e4m3fn if shared else torch.uint8)
            )
            weights.append(torch.empty((experts, n, k // 64, 2), device=device, dtype=torch.float8_e8m0fnu))
            expected.extend([(experts, n // 256, width // 32, 256, 32), (experts, n // 256, k // 64, 256)])
    packed = ll_a8._pack_weights(weights, device, local, True)
    assert [tuple(t.shape) for t in packed] == expected
    assert all(t.is_contiguous() for t in packed)
    with pytest.raises(ValueError, match="FP4"):
        ll_a8._pack_weights(weights, device, 13 - local, True)


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("native_a4", [False, True])
@pytest.mark.parametrize("capacity", [32, 1024])
def test_ll_registration_and_weight_lifetime(monkeypatch, experts, native_a4, capacity):
    from deep_ep_experimental.megamoe import validation

    # Validate the registered layout without allocating a 456 or 460 MiB window.
    layout = ll_a8.LL_LAYOUTS[experts]
    assert layout["capacity"] == (456 if experts == 384 else 460) << 20
    assert layout["combine"] == 67257344 and layout["combine_bytes"] == 120 << 20
    storage = torch.empty(layout["capacity"], dtype=torch.uint8, device="meta")
    ext = Mock()
    ext.LlTransport.return_value.buffer = storage
    owner = SimpleNamespace(
        group=Mock(),
        _runtime=SimpleNamespace(rank=3),
        _device=storage.device,
        hidden=5120,
        intermediate_hidden=2304,
        num_experts=experts,
        num_topk=6,
        num_shared_experts=1,
        mma_type="fp4xfp4" if native_a4 else "fp8xfp4",
        num_max_tokens_per_rank=capacity,
        route_weight_before_quant=True,
        variable_token_counts=False,
    )
    pg = Mock()
    pg._get_backend.return_value.get_hccl_comm_name.return_value = "ll_group"
    hosts = [r // 8 for r in range(64)]
    monkeypatch.setattr(ll_a8, "_group_and_hosts", lambda owner: (pg, hosts))
    monkeypatch.setattr(validation, "collective_check", lambda g, s, error: error is None or pytest.fail(error))
    events = []
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda d: events.append("sync")), raising=False)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group: events.append("barrier"))
    device = torch.device
    with monkeypatch.context() as mock:
        mock.setattr(torch, "device", lambda s: device("meta") if s == "npu" else device(s))
        instance = ll_a8.LlA8(owner, ext)
    ext.LlTransport.assert_called_once_with("ll_group", 3, layout["capacity"], hosts)
    assert events == ["sync", "barrier"]
    inputs = [("x", 5120), ("x_sf", 160), ("topk_idx", 6), ("topk_weights", 6)]
    if native_a4:
        inputs.extend([("x_fp4", 2560), ("x_fp4_sf", 160)])
        assert owner.x_fp4.dtype == torch.uint8 and owner.x_fp4_sf.dtype == torch.float8_e8m0fnu
    assert len(instance.inputs) == len(inputs)
    end = layout["combine"] + layout["combine_bytes"]
    for i, (name, columns) in enumerate(inputs):
        view = getattr(owner, name)
        assert instance.inputs[i] is view
        assert view.shape == (capacity, columns)
        assert view.storage_offset() * view.element_size() == layout[name]
        assert end <= layout[name]
        end = layout[name] + view.numel() * view.element_size()
    assert end <= layout["capacity"]
    assert owner.topk_idx.dtype == torch.int32
    assert instance.counts.shape == (experts // 64,)
    pack = Mock(return_value=[object()] * 8)
    monkeypatch.setattr(ll_a8, "_pack_weights", pack)
    weights = tuple(torch.zeros(1) for _ in range(8))

    def call(capture):
        return instance.forward(owner, capacity, weights, None, None, 10.0, capture)

    with pytest.raises(RuntimeError, match="warmup"):
        call(True)
    out, counts = call(False)
    assert counts is instance.counts
    ext.ll_a8_forward.assert_called_once_with(
        instance.transport, capacity, pack.return_value, out, counts, None, 10.0, native_a4
    )
    pack.assert_called_once_with(weights, storage.device, experts // 64, native_a4)
    call(True)
    assert pack.call_count == 1
    # A returned count array can be retained as the next cumulative stats tensor.
    _, owned = instance.forward(owner, capacity, weights, None, None, 10.0, False, return_counts=True)
    assert owned is not instance.counts
    assert ext.ll_a8_forward.call_args.args[4] is owned
    weights[2].add_(1)
    with pytest.raises(RuntimeError, match="warmup"):
        call(True)
    call(False)
    assert pack.call_count == 2
    if native_a4:
        owner.x_fp4_sf = owner.x_fp4_sf.clone()
    else:
        owner.topk_idx = owner.topk_idx.clone()
    with pytest.raises(ValueError, match="in place"):
        call(False)
