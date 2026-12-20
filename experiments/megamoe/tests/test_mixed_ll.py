"""CPU coverage for the EP64 public mixed LL owner and its three layer views."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from api_test_support import quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, backend as policy, mixed_ll


def group64(backend, monkeypatch):
    group = api.StoreGroup(None, 0, 64, prefix="mixedll")
    group.all_gather = Mock(side_effect=lambda value, label: [value] * 64)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: True)
    monkeypatch.setattr(backend.dist, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(backend.ext, "ll_a8_forward", Mock(), raising=False)
    monkeypatch.setattr(backend.ext, "buffer_size", lambda *a, **kw: (64 if kw.get("is_a4w4") else 68) << 20)
    monkeypatch.setattr(api, "_MegaRuntime", Mock(wraps=api._MegaRuntime))
    return group


@pytest.mark.parametrize("experts", (384, 448))
def test_public_ll_mixed_lifetime(backend, monkeypatch, experts):
    group = group64(backend, monkeypatch)
    allocations = []
    windows = []

    class Plan(backend.ext.Plan):
        def __init__(self, *args, **kwargs):
            super().__init__(*args)
            self.is_a4w4 = kwargs.get("is_a4w4", False)
            allocations.append((args[10], args[11]))
            assert not kwargs.get("peer_put")

    def bind(layer, ext):
        lease = SimpleNamespace(buffer=Mock())
        lease.buffer.numel.return_value = (456 if experts == 384 else 460) << 20
        windows.append((layer.mma_type, lease))
        return SimpleNamespace(transport=lease, packed=None)

    monkeypatch.setattr(backend.ext, "Plan", Plan)
    monkeypatch.setattr(mixed_ll, "LlA8", bind)
    owner = api.SymmBuffer.mixed_ll(group, experts, 1024, 6, 5120, 2304)
    api._MegaRuntime.assert_called_once()
    assert [name for name, _ in windows] == ["fp4xfp4", "fp8xfp4"]
    assert windows[0][1] is not windows[1][1]
    views = owner.a4w4, owner.a8w4, owner.a8w8
    assert all(v._runtime is owner._runtime and v._lock is owner._lock for v in views)
    assert [v.num_shared_experts for v in views] == [1, 1, 0]
    assert [v.peer_queues_reserved for v in views] == [True, True, False]
    assert owner.a8w8._ll_a8 is None and len({id(v.x) for v in views}) == 3
    assert owner.symmetric_buffer_bytes == owner._runtime.native.capacity + sum(t.buffer.numel() for _, t in windows)
    owner.prepare(32).prepare(1024).prepare(32)
    assert len(allocations) == 6 and allocations[:3] == allocations[3:]
    assert [v.routed_mode for v in views] == ["a4w4", "a8w4", "a8w8"]
    addr = 4096
    for start, size in allocations[:3]:
        assert start == addr
        addr += size
    assert addr - 4096 == owner._runtime.native.capacity
    with pytest.raises(RuntimeError, match="owner"):
        owner.a8w4.destroy()
    owner.destroy()
    owner.destroy()
    assert backend.events.count("close") == 1 and owner._runtime.closed
    assert all(v._ll_a8 is None and v.x is None and not v._plans_by_key for v in views)
    with pytest.raises((RuntimeError, ValueError), match="destroyed"):
        owner.prepare(32)


def test_second_registration_failure_closes_shared_runtime(backend, monkeypatch):
    group = group64(backend, monkeypatch)
    monkeypatch.setattr(mixed_ll, "LlA8", Mock(side_effect=[Mock(), RuntimeError("second W4 registration")]))
    with pytest.raises(RuntimeError, match="second W4 registration"):
        api.SymmBuffer.mixed_ll(group, 448, 1024, 6, 5120, 2304)
    assert backend.events.count("close") == 1
