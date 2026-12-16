# Copyright (c) 2026, Lu Lu
# Modified by candy_cloud_fly 2026

"""CPU checks for LL Host contracts; these do not qualify device kernels."""

from threading import Lock
from types import SimpleNamespace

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
    "dynamic,warm,failure,expected",
    [
        (False, False, None, ["prepare", "agree", "stream"]),
        (False, False, "local", ["prepare", "agree"]),
        (False, False, "peer", ["prepare", "agree"]),
        (False, True, None, ["stream"]),
        (True, False, None, ["stream"]),
    ],
)
def test_fixed_sdk_agrees_on_first_ll_prepare_before_work(monkeypatch, dynamic, warm, failure, expected):
    from deep_ep import _jit
    from deep_ep.utils import event

    pytest.importorskip("torch")
    buf = make_buffer()
    calls = []
    rt = buf._runtime
    rt.notify_lock = Lock()
    rt.notify_failed = False
    rt.low_latency_comm_args = object() if warm else None
    native = SimpleNamespace(shmem_dynamic_meta=True) if dynamic else SimpleNamespace()
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: None)

    def prepare(module, *, low_latency):
        assert module is native and low_latency
        calls.append("prepare")
        if failure == "local":
            raise ValueError("compiler failed")

    def agree(runtime, error, signature, operation, *, phase, force):
        assert runtime is rt and (error is not None) == (failure == "local")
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
    hidden = SimpleNamespace(shape=(8, 128), dtype="bfloat16")
    indices = SimpleNamespace(shape=(8, 2))
    with pytest.raises(RuntimeError, match="stream"):
        buf._dispatch_low_latency(hidden, indices, None, 32, 8, False, False, {})
    assert calls == expected
