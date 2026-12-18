# Copyright (c) 2026, Lu Lu
# Modified by candy_cloud_fly 2026

"""CPU checks for LL Host contracts; these do not qualify device kernels."""

from contextlib import nullcontext
import sys
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from deep_ep.backends.mesh_clos import elastic


def test_handle_schema(monkeypatch):
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    args = [True, 32, 1, 64, 0, None, None, 0, None, None, None, None, None, None, None, None]
    ht, ll = elastic.EPHandle(*args), elastic.EPHandle(*args, is_low_latency=True)
    assert vars(ht).keys() == vars(ll).keys()
    assert not ht.is_low_latency and ll.is_low_latency
    assert ll.dst is None and ll.forward_list is None
    assert ht.source_weights is None and ht.send_counts is None


def make_buffer(group=None):
    buffer = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    buffer._runtime = SimpleNamespace(group=group, rank=0, world_size=2, closed=True)
    return buffer


def test_no_group_does_not_read_inputs():
    assert make_buffer()._notify_low_latency(object(), 32) is None


@pytest.mark.parametrize(
    "cross_host,dynamic,warm,failure,expected",
    [
        (False, False, False, None, ["prepare", "agree", "stream"]),
        (False, False, False, "local", ["prepare", "agree"]),
        (False, False, False, "peer", ["prepare", "agree"]),
        (False, False, True, None, ["stream"]),
        (False, True, False, None, ["stream"]),
        (True, False, False, None, ["prepare", "map", "upload", "agree", "stream"]),
        (True, False, False, "local", ["prepare", "agree"]),
        (True, False, False, "peer", ["prepare", "map", "upload", "agree"]),
        (True, False, False, "mapping", ["prepare", "map", "agree"]),
        (True, False, False, "cpu", ["agree"]),
        (True, False, True, None, ["stream"]),
        (True, True, False, None, ["map", "upload", "agree", "stream"]),
        (True, True, False, "mapping", ["map", "agree"]),
        (True, True, False, "upload", ["map", "upload", "agree"]),
        (True, True, False, "wrong_npu", ["agree"]),
        (True, True, False, "indices", ["agree"]),
        (True, True, False, "weights", ["agree"]),
        (True, True, False, "scales", ["agree"]),
        (True, True, True, None, ["stream"]),
    ],
)
def test_ll_agrees_on_peer_mappings_before_work(monkeypatch, cross_host, dynamic, warm, failure, expected):
    from deep_ep import _jit
    from deep_ep.utils import event

    # Stop at the producer event before any Torch operation.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    buf = make_buffer(group=object())
    calls = []
    rt = buf._runtime
    rt.notify_lock = Lock()
    rt.notify_failed = False
    rt.cross_host = cross_host
    rt.low_latency_comm_args = object() if warm else None
    rt.stream, rt.native = SimpleNamespace(device="npu:0"), object()
    rt.ht_route_check_pending = cross_host

    def mapping(session):
        assert session is rt.native
        calls.append("map")
        if failure == "mapping":
            raise ValueError("unmapped peer")
        return b"table"

    def upload(table, device):
        assert table == b"table" and device == rt.stream.device
        calls.append("upload")
        if failure == "upload":
            raise ValueError("upload failed")
        return object()

    native = SimpleNamespace(shmem_dynamic_meta=dynamic, low_latency_comm_args=mapping)
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: SimpleNamespace(stream=nullcontext))
    monkeypatch.setattr(buf, "_upload_low_latency", upload)

    def prepare(module, *, low_latency):
        assert module is native and low_latency
        calls.append("prepare")
        if failure == "local":
            raise ValueError("compiler failed")

    def agree(runtime, error, signature, operation, *, phase, force):
        assert runtime is rt and (error is not None) == (failure not in (None, "peer"))
        if failure in ("cpu", "wrong_npu", "indices", "weights", "scales"):
            assert isinstance(error, ValueError) and "buffer NPU" in str(error)
        assert runtime.low_latency_comm_args is None
        assert not signature and operation == "Dispatch" and phase == 2 and force
        calls.append("agree")
        if failure:
            raise RuntimeError("before stream")

    def enter_stream():
        calls.append("stream")
        raise RuntimeError("reached stream")

    monkeypatch.setattr(_jit, "preload_mesh", prepare)
    monkeypatch.setattr(elastic, "_collective_check", agree)
    monkeypatch.setattr(event, "EventHandle", enter_stream)
    device = {"cpu": "cpu", "wrong_npu": "npu:1"}.get(failure, rt.stream.device)
    hidden = SimpleNamespace(shape=(8, 128), dtype="bfloat16", device=device)
    indices = SimpleNamespace(shape=(8, 2), device="cpu" if failure == "indices" else rt.stream.device)
    weights = SimpleNamespace(device="cpu" if failure == "weights" else rt.stream.device)
    if failure == "scales":
        hidden.dtype = "float8_e4m3fn"
        hidden = (hidden, SimpleNamespace(device="cpu"))
    with pytest.raises(RuntimeError, match="stream"):
        buf._dispatch_low_latency(hidden, indices, weights, 32, 8, False, False, {})
    assert calls == expected
    # On first use, only cross-host LL caches the table before the producer event.
    assert (rt.low_latency_comm_args is not None) == (warm or (cross_host and not failure))
    assert rt.ht_route_check_pending == cross_host


@pytest.mark.parametrize("cross_host", [False, True])
@pytest.mark.parametrize("jit_enabled,dynamic", [(True, True), (False, True), (False, False)])
def test_ll_checks_new_inputs_after_caching_address_table(monkeypatch, cross_host, jit_enabled, dynamic):
    from deep_ep.utils import event

    buf = make_buffer(group=object())
    buf._handle_token = object()
    rt = buf._runtime
    rt.world_size, rt.cross_host = 16, cross_host
    rt.notify_lock, rt.notify_failed = Lock(), False
    rt.stream = SimpleNamespace(device="npu:0", npu_stream=1)
    rt.native, rt.low_latency_comm_args = object(), None
    native = Mock(dispatch_jit_enabled=jit_enabled, shmem_dynamic_meta=dynamic)
    monkeypatch.setitem(sys.modules, "deep_ep._jit", None)
    agree = Mock()
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: SimpleNamespace(stream=nullcontext))
    monkeypatch.setattr(elastic, "_collective_check", agree)
    monkeypatch.setattr(event, "EventHandle", Mock())
    monkeypatch.setattr(event, "EventOverlap", Mock())
    monkeypatch.setattr(buf, "_upload_low_latency", Mock())

    hidden = Mock(shape=(32, 7168), dtype="float8_e4m3fn", device="npu:0")
    indices = Mock(shape=(32, 6), device="npu:0")
    weights, scales = Mock(device="npu:0"), Mock(device="npu:0")

    def dispatch():
        buf._dispatch_low_latency((hidden, scales), indices, weights, 256, 32, True, False, {"capacity_rows": 3072})

    dispatch()
    table = rt.low_latency_comm_args
    assert table is not None
    for value in (hidden, indices, weights, scales):
        value.device = "npu:1"
        with pytest.raises(ValueError, match="buffer NPU"):
            dispatch()
        value.device = "npu:0"
    indices.clone.assert_called_once()
    native.dispatch_low_latency.assert_called_once()
    dispatch()
    assert native.dispatch_low_latency.call_count == 2
    assert rt.low_latency_comm_args is table
    native.low_latency_comm_args.assert_called_once()
    assert agree.call_count == int(cross_host)


def test_first_ht_dispatch_checks_routes_collectively_and_only_caches_success(monkeypatch):
    checks = []

    def check():
        checks.append("query")
        if len(checks) == 1:
            raise RuntimeError("missing Clos on QP0")

    def agree(runtime, error, signature, operation, *, phase, force):
        assert operation == "Dispatch" and phase == 3 and force
        if error:
            raise error
        if len(checks) == 2:
            raise ValueError("another rank failed")

    rt = SimpleNamespace(
        native=SimpleNamespace(check_ht_routes=check), ht_route_check_pending=False, notify_failed=True
    )
    monkeypatch.setattr(elastic, "_collective_check", agree)
    elastic._check_ht_routes(rt)
    rt.ht_route_check_pending = True
    with pytest.raises(RuntimeError, match="previous communication launch failed"):
        elastic._check_ht_routes(rt)
    assert not checks and rt.ht_route_check_pending
    rt.notify_failed = False
    with pytest.raises(RuntimeError, match="QP0"):
        elastic._check_ht_routes(rt)
    with pytest.raises(ValueError, match="another rank"):
        elastic._check_ht_routes(rt)
    elastic._check_ht_routes(rt)
    elastic._check_ht_routes(rt)
    assert len(checks) == 3 and not rt.ht_route_check_pending
