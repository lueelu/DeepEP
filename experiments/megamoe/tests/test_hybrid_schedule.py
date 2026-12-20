"""CPU verification of the opt-in EP64 path, before measuring a single launch."""

from unittest.mock import Mock

import pytest

from api_test_support import quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, backend as policy
from deep_ep_experimental.megamoe.benchmark import check_hybrid_schedule, flash_options
from deep_ep_experimental.megamoe.hybrid_schedule import ALL, effective_schedule


@pytest.mark.parametrize("mode", ["a8w4", "a4w4"])
@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("mask", [0, 1, 2, 3, 256, ALL])
def test_hybrid_banks_and_queue_lifetime(backend, monkeypatch, mode, experts, early, mask):
    class Group(backend.dist.ProcessGroup):
        def size(self):
            return 64

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(
        backend.dist, "all_gather_object", lambda dst, val, **kw: dst.__setitem__(slice(None), [val] * 64)
    )
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: True)
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *args, **kw: 160 << 20)
    init = Mock()
    monkeypatch.setattr(backend.ext, "_init_combine_banks", init, raising=False)
    plans = []

    class Plan(backend.ext.Plan):
        def __init__(self, *args, **kw):
            super().__init__(*args)
            plans.append(kw)

    monkeypatch.setattr(backend.ext, "Plan", Plan)
    model = dict(num_experts=experts, num_shared_experts=1, num_topk=6, hidden=5120, intermediate_hidden=2304)
    opts = dict(combine_transport="hybrid", early_reduce=early, hybrid_schedule=mask)
    config = dict(model=model, bs_values=[1024], flash_profiles={f"{mode}/64/{experts}/1/1024": opts})
    assert flash_options(config, 64, mode) == opts
    assert flash_options(config, 32, mode) == {}
    a4 = mode == "a4w4"
    buf = api.SymmBuffer(
        Group(),
        num_max_tokens_per_rank=1024,
        ranks_per_node=8,
        mma_type="fp4xfp4" if a4 else "fp8xfp4",
        route_weight_before_quant=True,
        **model,
        **opts,
    )
    try:
        assert buf.peer_queues_reserved
        for bs in (512, 1024, 32, 512):
            buf.prepare(bs)
        assert len(plans) == 3
        assert all(p.get("hybrid_schedule", 0) == mask for p in plans)
        assert all(p["peer_put"] and p.get("early_reduce", False) is early for p in plans)
        if early:
            init.assert_called_once_with(4096, 160 << 20, 64, experts // 64, 1024, a4)
        else:
            init.assert_not_called()
    finally:
        buf.destroy()
    # The bank stride follows capacity even for a later call with a smaller BS.
    active = effective_schedule(mask, mode, experts, 512, early)
    schedule = dict(
        peer_put=1,
        hybrid_schedule=mask,
        hybrid_effective=active,
        hybrid_leading=0,
        hybrid_progress=int(bool(mask & 2)),
        routed_bits=4 if a4 else 8,
        combine_banks=1 + early,
        combine_bank_bytes=60 << 20,
    )
    res = dict(flash_schedule=schedule, prepared_bs=512, max_tokens=1024, symmetric_buffer_bytes=160 << 20)
    check_hybrid_schedule(opts, res, model, mode, True)
    enabled = effective_schedule(mask, mode, experts, 256, early)
    small = dict(
        res,
        prepared_bs=256,
        flash_schedule=dict(schedule, hybrid_effective=enabled, hybrid_leading=enabled & 1, hybrid_progress=0),
    )
    check_hybrid_schedule(opts, small, model, mode, True)
    for k, v in schedule.items():
        with pytest.raises(RuntimeError, match="mismatch"):
            check_hybrid_schedule(opts, dict(res, flash_schedule={**schedule, k: v + 1}), model, mode, True)
    with pytest.raises(RuntimeError, match="mismatch"):
        check_hybrid_schedule(opts, res, model, mode, False)
    with pytest.raises(RuntimeError, match="symmetric"):
        check_hybrid_schedule(opts, dict(res, symmetric_buffer_bytes=(1 + early) * (60 << 20) - 1), model, mode, True)
    check_hybrid_schedule({"combine_transport": "mte"}, {}, model, mode, False)


@pytest.mark.parametrize("world", [8, 16, 32, 64])
def test_no_hybrid_schedule_on_other_paths(backend, monkeypatch, world):
    class Group(backend.dist.ProcessGroup):
        def size(self):
            return world

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(
        backend.dist, "all_gather_object", lambda dst, val, **kw: dst.__setitem__(slice(None), [val] * world)
    )
    with pytest.raises(ValueError, match="hybrid_schedule"):
        api.SymmBuffer(
            Group(),
            384,
            1024,
            6,
            5120,
            2304,
            ranks_per_node=8,
            num_shared_experts=1,
            route_weight_before_quant=True,
            combine_transport="mte" if world == 64 else "hybrid",
            hybrid_schedule=1,
        )


@pytest.mark.parametrize(
    "experts, options, override, resource, udma, expected",
    [
        (384, {}, "", "", True, "mte"),
        (448, {}, "auto", "dedicated", True, "mte"),
        (384, {"capacity": 1024}, "auto", "dedicated", True, "mte"),
        (448, {"capacity": 96}, "auto", "dedicated", True, "mte"),
        (384, {"route_weight_before_quant": True, "capacity": 1024}, "", "", True, "hybrid"),
        (448, {"route_weight_before_quant": True, "capacity": 1024}, "auto", "dedicated", True, "hybrid"),
        (384, {"route_weight_before_quant": True}, "", "", True, "mte"),
        (384, {"route_weight_before_quant": True, "capacity": 1024, "ranks_per_node": 0}, "", "", True, "mte"),
        (384, {"combine_transport": "hybrid"}, "auto", "dedicated", True, "hybrid"),
        (384, {"mma_type": "fp4xfp4", "route_weight_before_quant": True}, "", "", True, "hybrid"),
        (
            448,
            {"mma_type": "fp4xfp4", "route_weight_before_quant": True, "combine_transport": "hybrid"},
            "auto",
            "dedicated",
            True,
            "hybrid",
        ),
        (384, {"num_shared_experts": 0, "combine_transport": "hybrid"}, "auto", "dedicated", True, "hybrid"),
        (384, {"combine_transport": "mte"}, "", "", True, "mte"),
        (384, {"num_shared_experts": 0}, "", "", True, "mte"),
        (448, {"num_shared_experts": 0}, "auto", "dedicated", True, "mte"),
        (320, {}, "", "", True, "mte"),
        (384, {"variable_token_counts": True}, "", "", True, "mte"),
        (384, {"activation": "swiglu_soft_clamp"}, "", "", True, "mte"),
        (384, {}, "mte", "", True, "mte"),
        (384, {}, "urma", "", True, "mte"),
        (384, {}, "", "elastic", True, "mte"),
        (384, {}, "", "", False, "mte"),
    ],
)
def test_flash_reserves_peer_queues_without_switching_compute_plan(
    backend, monkeypatch, experts, options, override, resource, udma, expected
):
    class Group64(backend.dist.ProcessGroup):
        def size(self):
            return 64

    def gather(out, value, **kwargs):
        out[:] = [value] * 64

    monkeypatch.setattr(backend.dist, "get_world_size", lambda group: group.size())
    monkeypatch.setattr(backend.dist, "all_gather_object", gather)
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *args, **kw: 160 << 20)
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: udma)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", override)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", resource)
    runtime = Mock(wraps=api._MegaRuntime)
    monkeypatch.setattr(api, "_MegaRuntime", runtime)
    options = {"ranks_per_node": 8, "num_shared_experts": 1, **options}
    small = options.get("mma_type") == "fp4xfp4" or options.get("combine_transport") == "hybrid"
    capacity = options.pop("capacity", 1024 if small else 4096)
    buf = api.SymmBuffer(Group64(), experts, capacity, 6, 5120, 2304, **options)
    try:
        assert runtime.call_args.kwargs.get("backend", "mte") == expected
        assert buf.peer_queues_reserved == (expected == "hybrid")
        assert not buf._urma_capable
        for bs in (1, 256, 257, 1024, 1025, 4096):
            if bs <= capacity:
                assert policy.select_call_backend(buf, bs) == "mte"
    finally:
        buf.destroy()
