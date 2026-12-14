# Copyright (c) 2026, Lu Lu
# Modified by candy_cloud_fly 2026

"""CPU checks for LL Host contracts; these do not qualify device kernels."""

from types import SimpleNamespace
from contextlib import contextmanager
import sys
import threading

import pytest

from deep_ep.backends.mesh_clos import elastic
from deep_ep.utils import event as events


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


@pytest.mark.parametrize("h,e,k", [(32, 16, 1), (3584, 384, 7), (3840, 384, 2),
                                  (4096, 640, 8), (8192, 1024, 8)])
@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("b", [0, 7, 32])
def test_ep16_dispatch_retains_pair8_for_every_shape(monkeypatch, h, e, k, smooth, capturing, b):
    device = SimpleNamespace(type="npu", index=0)
    caller = SimpleNamespace(device=0, npu_stream=1)
    comm = SimpleNamespace(device=0, npu_stream=2)
    active, launches, initializations = [caller], [], []

    class Tensor:
        def __init__(self, shape, dtype="torch.bfloat16", device=device):
            self.shape, self.dtype, self.device = shape, dtype, device

        def record_stream(self, stream):
            pass

        def clone(self):
            return Tensor(self.shape, self.dtype, self.device)

        def to(self, dtype):
            return Tensor(self.shape, dtype, self.device)

    class Event:
        def record(self, stream):
            pass

        def wait(self, stream):
            pass

    @contextmanager
    def stream(value):
        previous, active[0] = active[0], value
        try:
            yield
        finally:
            active[0] = previous

    npu = SimpleNamespace(stream=stream, current_device=lambda: 0,
                          current_stream=lambda _: active[0], Event=Event,
                          is_current_stream_capturing=lambda: capturing)
    torch = SimpleNamespace(Tensor=Tensor, empty=Tensor, int8="torch.int8", int32="torch.int32",
                            int64="torch.int64", float32="torch.float32")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(elastic, "npu_api", lambda: npu)
    monkeypatch.setattr(events, "npu_api", lambda: npu)

    def launch(session, tensors, *args):
        assert active[0] is comm and args[-1] == comm.npu_stream
        assert len(args) == 9
        launches.append(tensors)

    native = SimpleNamespace(dispatch_low_latency=launch, low_latency_pair8_tag=0x50325831)
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    runtime = SimpleNamespace(
        rank=0, world_size=16, closed=True, ll_backend="rdma", native=object(), stream=comm,
        notify_lock=threading.Lock(), notify_failed=False, notify_inflight=None,
        low_latency_comm_args=Tensor((1024,), "torch.uint8"),
        prepare_low_latency_dispatch=lambda *args: initializations.append(args),
    )
    buffer = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    buffer._runtime, buffer._handle_token = runtime, object()
    capacity = 32
    hidden = Tensor((b, h), "torch.bfloat16" if smooth else "torch.float8_e4m3fn")
    scales = None if smooth else Tensor((b, (h + 127) // 128), "torch.float32")
    table = Tensor((1, h), "torch.float32") if smooth else None
    output_rows = 16 * capacity * min(k, e // 16)
    # A shape capability dict cannot select a different EP16 metadata protocol.
    result = buffer._dispatch_low_latency(
        hidden if smooth else (hidden, scales), Tensor((b, k), "torch.int64"),
        Tensor((b, k), "torch.float32"), e, capacity, True, False,
        {"capacity_rows": output_rows, "pair8": False}, table,
    )
    handle, tensors = result[3], launches[0]
    assert tensors["pair8_plan"].shape == (2, capacity, 16)
    assert tensors["pair8_plan"].dtype == "torch.int32"
    assert handle.pair8_plan is tensors["pair8_plan"]
    assert handle.pair8_plan.shape == (2, capacity, 16)
    assert handle.num_tokens_per_rank is tensors["num_tokens_per_rank"]
    assert handle.num_tokens_per_rank.shape == (16,)
    assert handle.num_tokens_per_rank.dtype == "torch.int32"
    assert handle.num_tokens == b
    assert handle._put_route_tag == 0x50325831
    assert handle.destination_index is tensors["destination_index"]
    assert not {"token_type", "relay_read_index", "source_mask", "source_weights"}.intersection(tensors)
    assert all(getattr(handle, name) is None for name in
               ("token_type", "relay_read_index", "source_mask", "source_weights"))
    assert initializations and not runtime.notify_failed and runtime.notify_inflight is None
