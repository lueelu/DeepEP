# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Control-path fault injection; these tests do not establish NPU qualification."""

import importlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import deep_ep
from deep_ep import _runtime
from deep_ep.utils import event as events


@pytest.fixture(autouse=True)
def select_existing_pod_backend(monkeypatch):
    # These are the original Mesh+Clos runtime fault-injection tests. Real selection
    # and mixed-rank rejection are tested independently in test_machine_selection.
    from deep_ep import _machine
    from deep_ep import buffer
    from deep_ep.buffers import elastic

    monkeypatch.setattr(_machine, "select", lambda *a, **kw: {"machine_type": "mesh_clos", "source": "test"})
    monkeypatch.setattr(buffer, "require_native", lambda _: None)
    monkeypatch.setattr(elastic, "require_native", lambda _: None)


class FakeEvent:
    def __init__(self, log):
        self.log = log

    def record(self, stream):
        self.log.append(("record", stream))

    def wait(self, stream):
        self.log.append(("wait", stream))


@pytest.fixture
def event_backend(monkeypatch):
    log = []
    npu = SimpleNamespace(
        current_device=lambda: 0,
        current_stream=lambda device: "consumer",
        Event=lambda: FakeEvent(log),
    )
    monkeypatch.setattr(events, "npu_api", lambda: npu)
    return log, npu


def test_record_wait_hook_and_release(event_backend):
    log, _ = event_backend
    wrapper = events.EventOverlap(events.EventHandle())
    wrapper.register_hook_after_wait(lambda: log.append("hook"))
    with wrapper(release_handle=True):
        log.append("body")
    assert log == [("record", "consumer"), "body", ("wait", "consumer"), "hook"]
    assert wrapper.event is None
    with pytest.raises(AssertionError):
        wrapper.current_stream_wait()


def test_event_failure_does_not_drop_resources_or_hook(event_backend):
    log, _ = event_backend
    wrapper = events.EventOverlap(events.EventHandle())

    def hook():
        log.append("hook")

    wrapper.register_hook_after_wait(hook)

    def fail(stream):
        raise RuntimeError("wait fault")

    wrapper.event._event.wait = fail
    with pytest.raises(RuntimeError, match="wait fault"):
        wrapper.current_stream_wait(release_handle=True)
    assert wrapper.event is not None and wrapper.hook_after_wait is hook


def test_context_wait_runs_on_body_exception(event_backend):
    log, _ = event_backend
    wrapper = events.EventOverlap(events.EventHandle())
    with pytest.raises(ValueError, match="body"):
        with wrapper(True):
            raise ValueError("body")
    assert ("wait", "consumer") in log and wrapper.event is None


def test_empty_event_wrong_device_and_hooks(event_backend):
    _, npu = event_backend
    assert events.EventOverlap(None).event is None
    handle = events.EventHandle()
    npu.current_device = lambda: 1
    with pytest.raises(RuntimeError, match="another"):
        handle.current_stream_wait()
    wrapper = events.EventOverlap(handle)
    wrapper.register_hook_after_wait(lambda: None)
    with pytest.raises(AssertionError, match="already"):
        wrapper.register_hook_after_wait(lambda: None)


def test_explicit_stream_is_recorded_and_cross_device_is_rejected(event_backend):
    log, npu = event_backend
    stream = SimpleNamespace(device=SimpleNamespace(index=0))
    event = events.EventHandle(stream)
    assert event._stream is stream and event.event is event._event
    npu.current_stream = lambda device: "next-consumer"
    event.current_stream_wait()
    assert log == [("record", stream), ("wait", "next-consumer")]
    with pytest.raises(RuntimeError, match="another NPU device"):
        events.EventHandle(SimpleNamespace(device=SimpleNamespace(index=1)))
    assert len(log) == 2


@pytest.mark.parametrize("factory", [lambda: events.EventOverlap(), lambda: events.EventOverlap(None)])
def test_empty_wrapper_matches_upstream(factory):
    result = factory()
    calls = []
    result.register_hook_after_wait(lambda: calls.append("hook"))
    with result(True):
        assert result.event is None
    assert calls == []
    with pytest.raises(AssertionError):
        result.current_stream_wait()
    with pytest.raises(AssertionError):
        result.wait()


def test_duck_typed_event_release_and_hook_result():
    log = []
    event = SimpleNamespace(current_stream_wait=lambda: log.append("wait"))
    retained = (object(),)
    overlap = events.EventOverlap(event, retained)
    overlap.register_hook_after_wait(lambda: 42)
    assert overlap.wait() == 42
    assert overlap.wait() is None
    assert log == ["wait", "wait"]
    overlap.current_stream_wait(release_handle=True)
    assert overlap.event is None and overlap.extra_tensors is retained
    with overlap:
        pass  # A released wrapper is also an empty wrapper upstream.
    with pytest.raises(AssertionError):
        overlap.current_stream_wait()
    invalid = events.EventOverlap(object())
    with pytest.raises(AttributeError):
        invalid.wait()


def test_failed_hook_is_retained_for_retry():
    overlap = events.EventOverlap(SimpleNamespace(current_stream_wait=lambda: None))
    calls = []

    def hook():
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("epilogue failed")
        return 7

    overlap.register_hook_after_wait(hook)
    with pytest.raises(ValueError):
        overlap.current_stream_wait(True)
    assert overlap.event is not None and overlap.hook_after_wait is hook
    assert overlap.current_stream_wait(True) == 7
    assert overlap.event is None and overlap.hook_after_wait is None


def test_resources_track_both_streams_before_release(event_backend, monkeypatch):
    import gc
    import weakref

    log, npu = event_backend

    class Tensor:
        device = SimpleNamespace(type="npu", index=0)

        def record_stream(self, stream):
            log.append(("tensor", stream))

    class Owner:
        pass

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor))
    tensor, owner = Tensor(), Owner()
    owner_ref, tensor_ref = weakref.ref(owner), weakref.ref(tensor)
    event = events.EventHandle()
    overlap = events.EventOverlap._from_resources(event, (tensor, owner))
    del tensor, owner
    gc.collect()
    assert owner_ref() is not None and tensor_ref() is not None
    npu.current_stream = lambda device: "next-consumer"
    original_wait = event._event.wait

    def fail(stream):
        raise RuntimeError("wait failed")

    event._event.wait = fail
    with pytest.raises(RuntimeError, match="wait failed"):
        overlap.current_stream_wait(True)
    assert owner_ref() is not None and tensor_ref() is not None
    event._event.wait = original_wait
    overlap.current_stream_wait(True)
    gc.collect()
    assert log == [
        ("record", "consumer"),
        ("tensor", "consumer"),
        ("wait", "next-consumer"),
        ("tensor", "next-consumer"),
    ]
    assert owner_ref() is None and tensor_ref() is None
    assert overlap._retained_objects is None


def test_events_do_not_load_native_extension(event_backend, monkeypatch):
    from deep_ep import _native

    monkeypatch.setattr(_native, "require_native", lambda _: pytest.fail("event loaded a backend extension"))
    events.EventOverlap(events.EventHandle()).current_stream_wait()


@pytest.mark.parametrize("consume_outputs", [True, False])
@pytest.mark.parametrize("same_stream_outputs", [True, False])
def test_selected_consumers_preserve_producer_protection_and_ownership(
    event_backend, monkeypatch, consume_outputs, same_stream_outputs
):
    import gc
    import weakref

    from deep_ep.backends.direct import elastic

    log, npu = event_backend

    class Tensor:
        device = SimpleNamespace(type="npu", index=0)

        def __init__(self, name):
            self.name = name

        def record_stream(self, stream):
            log.append((self.name, stream))
            if stream == "broken-consumer":
                raise RuntimeError("registration failed")

    class Owner:
        pass

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor))
    producer = SimpleNamespace(device=0)
    instance = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    instance._communication_stream = producer
    output, plan, source, owner = Tensor("output"), Tensor("plan"), Tensor("source"), Owner()
    refs = [weakref.ref(value) for value in (output, plan, source, owner)]
    overlap = instance._finish_comm_event(
        True,
        (output, plan, source, owner),
        consumer_tensors=(output,) if consume_outputs else (),
        producer_tensors=(source,) if same_stream_outputs else None,
    )
    assert log == [("record", producer)] + (
        [("source", producer)]
        if same_stream_outputs
        else [("output", producer), ("plan", producer), ("source", producer)]
    )
    del output, plan, source, owner
    gc.collect()
    assert all(ref() is not None for ref in refs)

    if consume_outputs:
        npu.current_stream = lambda device: "broken-consumer"
        with pytest.raises(RuntimeError, match="registration failed"):
            overlap.current_stream_wait(release_handle=True)
        assert overlap.event is not None and all(ref() is not None for ref in refs)

    for stream in ("consumer-one", "consumer-two"):
        npu.current_stream = lambda device, current=stream: current
        begin = len(log)
        overlap.current_stream_wait(release_handle=stream == "consumer-two")
        assert log[begin:] == [("wait", stream)] + ([("output", stream)] if consume_outputs else [])
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("comm_allocation", [False, True])
@pytest.mark.parametrize("transport", ["udma", "mte"])
def test_direct_v1_layout_dispatch_streams(event_backend, monkeypatch, comm_allocation, transport):
    import weakref
    from collections import namedtuple
    from contextlib import contextmanager

    from deep_ep.backends.direct import buffer

    log, npu = event_backend
    device = namedtuple("Device", "type index")("npu", 0)
    caller, comm, third = (SimpleNamespace(stream_id=i, device=device) for i in range(3))
    current = caller
    storage = object()
    shared = transport == "udma"

    @contextmanager
    def switch(stream):
        nonlocal current
        previous, current = current, stream
        try:
            yield
        finally:
            current = previous

    class Tensor:
        def __init__(self, name, owner=None):
            self.device, self.name, self.owner = device, name, owner

        def untyped_storage(self):
            return self.owner if self.owner is not None else self

        def record_stream(self, stream):
            log.append((self.name, stream))

        def size(self, dim):
            return 32 if self.name in ("cp", "rcp") and dim == 1 else 8

    def dispatch(*args):
        assert current is comm
        if args[8] is not None:
            plan = args[20] if args[20] is not None or not shared else Tensor("rebuilt")
            return (Tensor("cached"), None, None, None, [], None, None, None, None, None, plan, None)
        rp, cp, rcp, head = (Tensor(name, storage if shared else None) for name in ("rp", "cp", "rcp", "head"))
        plan = Tensor("plan", storage) if shared else None
        return (
            Tensor("x"),
            None,
            Tensor("idx"),
            Tensor("w"),
            [],
            rp,
            cp,
            rcp,
            Tensor("src"),
            head,
            plan,
            Tensor("combine", storage) if shared else None,
        )

    npu.current_stream = lambda device=None: current
    npu.stream = switch
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor, npu=npu))
    buf = object.__new__(buffer.Buffer)
    buf._destroyed = False
    buf._udma_auto_policy = buf._num_max_tokens_per_rank = buf._failed_event_tensors = None
    buf.transport, buf._udma_schedule = transport, "peer"
    buf.num_device_aiv = 64
    buf._udma_dispatch_peer_order = buf._udma_combine_peer_order = "rank"
    buf._communication_stream = comm
    count_storage = object()
    buf._native = SimpleNamespace(
        get_dispatch_layout=lambda *args: (Tensor("rank"), None, Tensor("expert"), Tensor("mask")),
        get_dispatch_layout_v2_simt=lambda *args: (
            Tensor("rank", count_storage),
            None,
            Tensor("expert", count_storage),
            Tensor("mask"),
        ),
        intranode_dispatch_with_plan=dispatch,
    )
    config = buffer.Config(32, udma_peers_per_worker=4, udma_wqes_per_visit=8)
    flags = dict(async_finish=True, allocate_on_comm_stream=comm_allocation)
    topk = Tensor("topk")
    rank, _, expert, mask, layout = buf.get_dispatch_layout(topk, 128, **flags)
    result = buf.dispatch(
        Tensor("input"),
        topk_idx=topk,
        topk_weights=Tensor("weights"),
        config=config,
        num_tokens_per_rank=rank,
        num_tokens_per_expert=expert,
        is_token_in_rank=mask,
        previous_event=layout,
        **flags,
    )
    handle, event = result[-2:]
    event.current_stream_wait()
    data = ("x", "idx", "w")
    fields = ("rp", "cp", "rcp", "src", "mask", "head")
    counts = ("rank", "mask") if shared else ("rank", "expert", "mask")
    routes = ("rp", "src", "mask") if shared else fields
    assert [(name, s) for name, s in log if name not in ("record", "wait")] == [
        (name, caller) for name in counts + data + routes
    ]
    assert [s for name, s in log if name == "record"] == [caller, comm] + ([] if comm_allocation else [caller]) + [comm]
    assert [s for name, s in log if name == "wait"] == [comm] * (2 if comm_allocation else 3) + [caller]

    def permute(*args):
        assert current is comm
        if args[7] is None:
            owner = object() if shared else None
            metadata = tuple(Tensor(name, owner) for name in ("offsets", "actual", "mapping"))
        else:
            metadata = args[7:10]
        return Tensor("expanded"), None, Tensor("weights"), *metadata

    buf._native.permute = permute
    registered = ("expanded", "weights", "offsets") + (() if shared else ("actual", "mapping"))
    ph = None
    for _ in range(2):
        log.clear()
        options = dict(recv_topk_idx=result[1], num_tokens_per_expert=[4, 4]) if ph is None else dict(handle=ph)
        _, _, next_handle, done = buf.permute(result[0], topk_weights=result[2], **options, **flags)
        assert ph is None or ph is next_handle
        ph = next_handle
        assert [(name, s) for name, s in log if name not in ("record", "wait")] == [
            (name, caller) for name in registered
        ]
        log.clear()
        with switch(third):
            done.current_stream_wait(release_handle=True)
        assert log == [("wait", third)] + [(name, third) for name in registered]

    log.clear()
    with switch(third):
        layout.current_stream_wait(release_handle=True)
        assert log == [("wait", third)] + [(name, third) for name in counts]
        for cached_handle in (handle, tuple(handle)):
            cached = buf.dispatch(Tensor("input"), handle=cached_handle, config=config, **flags)[-1]
            log.clear()
            with switch(caller):
                cached.current_stream_wait(release_handle=True)
            expected = routes + ("rebuilt",) if shared and type(cached_handle) is tuple else routes
            assert log == [("wait", caller)] + [(name, caller) for name in ("cached",) + expected]
        buffer_ref = weakref.ref(buf)
        head_ref = weakref.ref(handle[5])
        del buf
        assert buffer_ref() is not None
        del handle, result, cached_handle
        assert buffer_ref() is None
        assert head_ref() is not None
        log.clear()
        event.current_stream_wait()
        event.current_stream_wait(release_handle=True)
        assert log == [("wait", third)] + [(name, third) for name in data + routes] + [("wait", third)]
        assert head_ref() is None


@pytest.mark.parametrize("comm_allocation", [False, True])
@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_direct_dispatch_handle_consumer_lifetime(event_backend, monkeypatch, comm_allocation, expanded, shared):
    import weakref
    from typing import NamedTuple

    from deep_ep.backends.direct import elastic

    log, npu = event_backend
    device_queries = []
    route_storage, permute_storage = object(), object()
    failure_field = "rp" if shared else "head"

    class Device(NamedTuple):
        type: str
        index: int

    class Tensor:
        @property
        def device(self):
            device_queries.append(self.name)
            return Device("npu", 0)

        def __init__(self, name):
            self.name = name

        def untyped_storage(self):
            if shared and self.name in ("rp", "cp", "rcp", "head", "plan", "combine", "ranks", "experts", "counts"):
                return route_storage
            if shared and self.name in ("offsets", "actual", "mapping"):
                return permute_storage
            return self

        def record_stream(self, stream):
            log.append((self.name, stream))
            if self.name == failure_field and stream == "broken":
                raise RuntimeError("route registration failed")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor, npu=npu))
    instance = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    instance._communication_stream = SimpleNamespace(device=0)
    public = ("idx", "ranks", "experts", "counts")
    layout = ("rp", "cp", "rcp", "recv", "membership", "head")
    permute = ("offsets", "actual", "mapping") if expanded else ()
    routes = ("rp", "recv", "membership") if shared else layout + ("plan", "combine")
    fields = ("idx",) + routes + (permute[:1] if shared else public[1:] + permute)
    handle = elastic.EPHandle(expanded, 8, 1, 16, 32, Tensor("idx"), 8, 0, [], *map(Tensor, public[1:]), None, None)
    handle._buffer_owner = instance
    handle._dispatch_layout = tuple(map(Tensor, layout))
    handle._dispatch_plan = Tensor("plan")
    handle._combine_plan = Tensor("combine")
    handle._permute_layout = (*map(Tensor, permute), [8]) if expanded else None
    outputs = (Tensor("x"), Tensor("scales"), None, None)

    def register(stream, handle, cached=False):
        npu.current_stream = lambda device: stream
        log.clear()
        return elastic._register_dispatch_consumers(
            outputs, handle, cached=cached, allocate_on_comm_stream=comm_allocation, asynchronous=not cached
        )

    data = ("x", "scales")
    consumers, streams = register("caller", handle)
    assert log == [(name, "caller") for name in data + (fields if comm_allocation else ("idx",))]
    device_queries.clear()
    event = instance._finish_comm_event(
        True,
        (*outputs, handle._dispatch_plan),
        retain_only=(handle._dispatch_layout, handle._dispatch_plan, handle._combine_plan),
        consumer_tensors=consumers,
        producer_tensors=(),
        consumer_streams=streams,
    )
    assert not device_queries
    register("caller", handle, cached=True)
    assert log == [(name, "caller") for name in data]
    register("other", handle, cached=True)
    assert log == [(name, "other") for name in data + fields]
    log.clear()
    handle_ref, buffer_ref = weakref.ref(handle), weakref.ref(instance)
    ref = weakref.ref(handle._dispatch_layout[5])
    del handle, instance, consumers
    assert handle_ref() is None and buffer_ref() is None
    device_queries.clear()
    npu.current_stream = lambda device: "caller"
    event.current_stream_wait()
    assert log == [("wait", "caller")]
    assert "head" not in device_queries
    npu.current_stream = lambda device: "broken"
    with pytest.raises(RuntimeError, match="route registration failed"):
        event.current_stream_wait(release_handle=True)
    assert event.event is not None and ref() is not None
    log.clear()
    npu.current_stream = lambda device: "third"
    event.current_stream_wait(release_handle=True)
    assert log == [("wait", "third")] + [(name, "third") for name in data + fields]
    assert ref() is None


@pytest.mark.parametrize("expanded", [False, True])
def test_direct_v2_events_do_not_retain_buffer(event_backend, monkeypatch, expanded):
    import weakref
    from collections import namedtuple

    from deep_ep.backends.direct import elastic

    _, npu = event_backend
    caller = SimpleNamespace(device=0, stream_id=0)
    npu.current_stream = lambda device=None: caller

    class Tensor:
        device = namedtuple("Device", "type index")("npu", 0)

        def size(self, dim):
            return 8

        def record_stream(self, stream):
            pass

    class Native:
        dispatch_host_entry_version = 1

        def intranode_dispatch_from_topk(self, *args):
            result = (Tensor(), None, Tensor(), None, [8], *(Tensor() for _ in range(6)))
            return result, tuple(Tensor() for _ in range(4)), Tensor()

        def intranode_dispatch_with_plan(self, *args):
            return Tensor(), None, None, None, [], None, None, None, None, None, args[20], None

        def permute(self, *args):
            layout = args[7:10] if args[7] is not None else (Tensor(), Tensor(), Tensor())
            return Tensor(), None, None, *layout

        def unpermute(self, *args):
            return Tensor(), None

        def _intranode_combine_begin(self, *args):
            # The native epilogue keeps BufferRuntime alive even after run().
            return SimpleNamespace(owner=self, run=lambda: (Tensor(), None))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor, npu=npu))
    monkeypatch.setattr(elastic, "load_native_module", lambda: Native)
    monkeypatch.setattr(elastic, "_validate_dispatch_tensors", lambda *args: None)
    monkeypatch.setattr(elastic, "_validate_combine_tensors", lambda *args: None)
    monkeypatch.setenv("DEEPEP_CLOS_DISPATCH_HOST_ENTRY", "1")
    monkeypatch.setenv("DEEPEP_CLOS_DISPATCH_HOST_TIMING", "0")
    buf = object.__new__(elastic.ElasticBuffer)
    buf._destroyed = buf._fused_layout_notify = buf._use_early_single_source_combine = False
    buf._unpermute_pipeline_chunk_tokens = 0
    buf._communication_stream = SimpleNamespace(device=0, stream_id=1)
    buf._native, buf._handle_token = Native(), object()
    buf.transport, buf._udma_schedule = "udma", "peer"
    buf._udma_auto_policy, buf._udma_config = None, elastic.Config(32)
    buf.group, buf.num_ranks, buf.num_device_aiv = None, 2, 64
    buf.num_max_tokens_per_rank, buf.hidden, buf.num_topk = 8, 8, 8
    buf.use_fp8_dispatch = buf.allow_hybrid_mode = False
    buf.num_bytes = 128 << 20

    flags = dict(async_with_compute_stream=True, allocate_on_comm_stream=True)
    recv, _, _, handle, fresh = buf.dispatch(
        Tensor(), topk_idx=Tensor(), num_experts=8, do_expand=expanded, do_handle_copy=False, **flags
    )
    cached = buf.dispatch(Tensor(), handle=handle, do_expand=expanded, **flags)[-1]
    combined = buf.combine(recv, handle, **flags)[-1]
    buffer_ref, native_ref, handle_ref = weakref.ref(buf), weakref.ref(buf._native), weakref.ref(handle)
    topk = weakref.ref(handle.topk_idx)
    routes = [weakref.ref(handle._dispatch_layout[5]), weakref.ref(handle._combine_plan)]
    if expanded:
        routes.append(weakref.ref(handle._permute_layout[2]))
    del buf
    assert buffer_ref() is not None and native_ref() is not None
    del handle
    assert handle_ref() is None and buffer_ref() is None and native_ref() is None

    fresh.current_stream_wait(release_handle=True)
    assert topk() is not None
    cached.current_stream_wait(release_handle=True)
    assert topk() is None and all(ref() is not None for ref in routes)
    combined.current_stream_wait(release_handle=True)
    assert all(ref() is None for ref in routes)


def test_dispatch_wait_reuses_registered_stream_and_protects_new_consumers(event_backend, monkeypatch):
    import gc
    import weakref

    from deep_ep.backends.direct import elastic

    log, npu = event_backend

    class Stream:
        # Framework stream wrappers can differ in identity while naming the same stream.
        def __init__(self, number):
            self.number = number

        def __eq__(self, other):
            return isinstance(other, Stream) and self.number == other.number

    class Tensor:
        device = SimpleNamespace(type="npu", index=0)

        def __init__(self, name):
            self.name = name
            self.fail = False

        def record_stream(self, stream):
            log.append((self.name, stream.number))
            if self.fail:
                raise RuntimeError("registration failed")

    class Owner:
        pass

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor))
    instance = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    instance._communication_stream = SimpleNamespace(device=0)
    first, second, source, owner = Tensor("first"), Tensor("second"), Tensor("source"), Owner()
    refs = [weakref.ref(t) for t in (first, second, source, owner)]
    overlap = instance._finish_comm_event(
        True,
        (first, second, source, owner),
        consumer_tensors=(first, second),
        producer_tensors=(),  # Native already protects all producer use.
        consumer_streams=(Stream(1),),  # Outputs were registered before dispatch returned.
    )
    assert len(log) == 1 and log[0][0] == "record"
    npu.current_stream = lambda device: Stream(1)
    overlap.wait()
    overlap.wait()
    assert [item[0] for item in log] == ["record", "wait", "wait"]
    npu.current_stream = lambda device: Stream(2)
    second.fail = True
    with pytest.raises(RuntimeError, match="registration failed"):
        overlap.current_stream_wait(True)
    assert overlap.event is not None and len(overlap._consumer_streams) == 1
    second.fail = False
    begin = len(log)
    overlap.wait()
    assert log[begin + 1 :] == [("first", 2), ("second", 2)]
    begin = len(log)
    overlap.wait()
    assert [item[0] for item in log[begin:]] == ["wait"]
    del first, second, source, owner
    gc.collect()
    assert all(ref() is not None for ref in refs)
    original_wait = overlap.event._event.wait

    def fail_wait(stream):
        raise RuntimeError("wait failed")

    overlap.event._event.wait = fail_wait
    with pytest.raises(RuntimeError, match="wait failed"):
        overlap.current_stream_wait(True)
    assert all(ref() is not None for ref in refs)
    overlap.event._event.wait = original_wait
    npu.current_stream = lambda device: Stream(3)
    begin = len(log)
    overlap.current_stream_wait(True)
    assert log[begin + 1 :] == [("first", 3), ("second", 3)]
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert overlap._consumer_streams is None


@pytest.mark.parametrize("value", [None, -1, 0, True, 1.5, 2**63])
def test_capacity_rejection(value):
    with pytest.raises(ValueError):
        _runtime.integer("capacity", value, 2 << 20, 1 << 30)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "tcp://localhost:9000",
        "tcp://127.0.0.1:80",
        "tcp://127.0.0.1:65536",
        "tcp://127.0.0.1:1/",
        "udp://127.0.0.1:9000",
    ],
)
def test_invalid_endpoint(monkeypatch, value):
    monkeypatch.setenv("DEEPEP_SHMEM_ENDPOINT", value)
    with pytest.raises(ValueError):
        _runtime.endpoint()


def test_host_boot_id_is_read_from_proc(monkeypatch):
    def read(path):
        assert path.as_posix() == "/proc/sys/kernel/random/boot_id"
        return " 11111111-2222-4333-8444-555555555555\n"

    monkeypatch.setattr(_runtime.Path, "read_text", read)
    assert _runtime._host_boot_id() == "11111111222243338444555555555555"


@pytest.mark.parametrize("value", ["", "cpu1", "not-a-uuid", "\ufffd"])
def test_invalid_host_boot_id_returns_collective_failure_marker(monkeypatch, value):
    monkeypatch.setattr(_runtime.Path, "read_text", lambda _: value)
    assert _runtime._host_boot_id() == ""


def test_unreadable_host_boot_id_returns_collective_failure_marker(monkeypatch):
    def unreadable(_):
        raise PermissionError("proc is not readable")

    monkeypatch.setattr(_runtime.Path, "read_text", unreadable)
    assert _runtime._host_boot_id() == ""


@pytest.mark.parametrize(
    "cls,options",
    [
        (deep_ep.Buffer, {"low_latency_mode": True}),
        (deep_ep.Buffer, {"num_scaleout_bytes": 1024, "explicitly_destroy": True}),
        (deep_ep.Buffer, {"allow_multinode_memory_transport": True, "explicitly_destroy": True}),
        (deep_ep.Buffer, {"allow_memory_transport_for_low_latency_mode": False, "explicitly_destroy": True}),
        (deep_ep.Buffer, {"num_qps_per_rank": 32, "explicitly_destroy": True}),
        (deep_ep.Buffer, {"comm": object()}),
        (deep_ep.Buffer, {}),
        (deep_ep.ElasticBuffer, {"use_fp8_dispatch": True}),
        (deep_ep.ElasticBuffer, {"num_cpu_bytes": 1024}),
        (deep_ep.ElasticBuffer, {"num_device_timeout_secs": 1}),
        (deep_ep.ElasticBuffer, {"num_allocated_qps": 1, "num_bytes": 4 << 20, "explicitly_destroy": True}),
        (deep_ep.ElasticBuffer, {"explicitly_destroy": True}),
        (deep_ep.ElasticBuffer, {}),
    ],
)
def test_unsupported_constructor_before_runtime(monkeypatch, cls, options):
    module = importlib.import_module(cls.__init__.__module__)
    monkeypatch.setattr(module, "require_native", lambda operation: None)

    def forbidden(*args):
        pytest.fail("Acquired runtime for unsupported option")

    monkeypatch.setattr(module, "Runtime", forbidden)
    with pytest.raises(NotImplementedError):
        cls(None, **options)


def test_close_failure_retains_owner(monkeypatch):
    runtime = object.__new__(_runtime.Runtime)
    runtime.closed = False
    runtime.ensure_alive = lambda: None
    runtime.stream = SimpleNamespace(synchronize=lambda: None)

    def fail():
        raise RuntimeError("close fault")

    runtime.native = SimpleNamespace(close=fail)
    monkeypatch.setattr(_runtime, "_OWNERS", {runtime})
    with pytest.raises(RuntimeError, match="close fault"):
        runtime.close()
    assert runtime in _runtime._OWNERS and not runtime.closed
    runtime.native.close = lambda: None
    runtime.close()
    runtime.close()
    assert not _runtime._OWNERS and runtime.closed


def test_scaleup_capacity_reaches_runtime_without_translation(monkeypatch):
    module = importlib.import_module(deep_ep.Buffer.__init__.__module__)
    monkeypatch.setattr(module, "require_native", lambda operation: None)
    calls = []
    resource = SimpleNamespace(closed=True)

    def create(group, capacity):
        calls.append((group, capacity))
        return resource

    monkeypatch.setattr(module, "Runtime", create)
    group = object()
    buffer = deep_ep.Buffer(group, num_scaleup_bytes=4 << 20, explicitly_destroy=True)
    assert calls == [(group, 4 << 20)]
    assert buffer._runtime is resource


@pytest.mark.parametrize("option, expected", [({}, True), ({"use_1g_huge_pages": False}, False)])
def test_elastic_huge_page_default_and_opt_out(monkeypatch, option, expected):
    module = importlib.import_module(deep_ep.ElasticBuffer.__init__.__module__)
    monkeypatch.setattr(module, "require_native", lambda _: None)
    calls = []
    monkeypatch.setattr(module, "Runtime", lambda *a, **kw: calls.append(kw) or SimpleNamespace(closed=True))
    deep_ep.ElasticBuffer(rank=0, world_size=32, num_bytes=2 << 20, explicitly_destroy=True, **option)
    assert calls[0]["use_1g_huge_pages"] is expected
    assert calls[0]["debug_collectives"] is False


def test_elastic_debug_collectives_reaches_runtime(monkeypatch):
    module = importlib.import_module(deep_ep.ElasticBuffer.__init__.__module__)
    monkeypatch.setattr(module, "require_native", lambda _: None)
    calls = []
    monkeypatch.setattr(module, "Runtime", lambda *a, **kw: calls.append(kw) or SimpleNamespace(closed=True))
    deep_ep.ElasticBuffer(group=object(), num_bytes=2 << 20, explicitly_destroy=True, debug_collectives=True)
    assert calls[0]["debug_collectives"] is True


@pytest.mark.parametrize("debug", [True, 0, 1, "true", None])
def test_debug_collectives_requires_bool_and_group(monkeypatch, debug):
    monkeypatch.setattr(_runtime, "require_native", lambda _: None)
    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://127.0.0.1:19091")
    with pytest.raises(ValueError if debug is True else TypeError, match="debug_collectives"):
        _runtime.Runtime(None, 2 << 20, rank=0, world_size=2, debug_collectives=debug)


@pytest.mark.parametrize("kind", ["ordinary", "combine", "mpi", "combine-mpi"])
@pytest.mark.parametrize("huge", [False, True])
def test_huge_page_option_reaches_native_factory(monkeypatch, kind, huge):
    calls = []

    def factory(*args):
        calls.append(args)
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://127.0.0.1:19091")
    monkeypatch.setattr(
        _runtime,
        "require_native",
        lambda _: SimpleNamespace(
            Runtime=factory,
            create_combine_runtime=factory,
            create_mpi_runtime=factory,
            next_instance_id=lambda: 0,
            instance_unique_id=lambda: [0] * 128,
            runtime_busy=lambda: False,
        ),
    )
    monkeypatch.setattr(
        _runtime,
        "npu_api",
        lambda: SimpleNamespace(
            current_device=lambda: 0, Stream=lambda **kw: SimpleNamespace(synchronize=lambda: None)
        ),
    )
    monkeypatch.setenv("PMI_RANK", "0")
    monkeypatch.setenv("PMI_SIZE", "32")
    runtime = _runtime.Runtime(
        None,
        2 << 20,
        udma=True,
        rank=0,
        world_size=32,
        bootstrap="mpi" if "mpi" in kind else "default",
        combine_only="combine" in kind,
        use_1g_huge_pages=huge,
    )
    assert len(calls) == 1 and calls[0][-1 if kind == "mpi" else -2] is huge
    assert runtime.use_1g_huge_pages is huge
    if kind != "mpi":
        assert calls[0][-1] == []
    runtime.close()


def test_import_does_not_load_framework_or_extension():
    root = Path(deep_ep.__file__).resolve().parent.parent
    code = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'torch', 'torch_npu'} or name == 'deep_ep._C':
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
import deep_ep
assert {'Buffer', 'ElasticBuffer', 'EPHandle', 'Config', 'EventHandle', 'EventOverlap',
        'permute', 'unpermute'} <= set(deep_ep.__all__)
assert 'deep_ep.token_layout' not in sys.modules
assert callable(deep_ep.permute) and callable(deep_ep.unpermute)
"""
    result = subprocess.run(
        [sys.executable, "-S", "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mismatch", [None, "capacity", "timeout", "endpoint", "busy", "engine", "debug"])
@pytest.mark.parametrize("debug", [False, True])
def test_bootstrap_without_host_device_checks(monkeypatch, mismatch, debug):
    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://xxx.xxx.xxx.xxx:xxxxx")
    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "rank_and_world", lambda *args: (0, 2))
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    created = []
    native = SimpleNamespace(
        next_instance_id=lambda: 0,
        instance_unique_id=lambda: [0] * 128,
        runtime_busy=lambda: False,
        Runtime=lambda *args: created.append(args) or SimpleNamespace(close=lambda: None),
    )
    monkeypatch.setattr(_runtime, "require_native", lambda operation: native)
    monkeypatch.setattr(
        _runtime,
        "npu_api",
        lambda: SimpleNamespace(
            current_device=lambda: 0, Stream=lambda **kwargs: SimpleNamespace(synchronize=lambda: None)
        ),
    )

    def gather(peers, local, group):
        # Only collective resource settings remain; no host name or device index.
        assert local.numel() == 5
        assert local.tolist()[:2] == [2 << 20, 120]
        assert local.tolist()[3:] == [0, 16 * int(debug)]
        assert not torch.is_inference(local)
        with torch.inference_mode(False):
            peers[0].copy_(local)
            peers[1].copy_(local)
            if mismatch:
                index = {"capacity": 0, "timeout": 1, "endpoint": 2, "busy": 3, "engine": 4, "debug": 4}[mismatch]
                peers[1][index] += 16 if mismatch == "debug" else 1

    monkeypatch.setattr(dist, "all_gather", gather)
    monkeypatch.setattr(
        dist, "all_gather_object", lambda out, value, group: out.__setitem__(slice(None), [value, value])
    )
    if mismatch:
        message = {
            "capacity": "workspace capacity",
            "timeout": "timeout",
            "endpoint": "bootstrap endpoint",
            "busy": "already owns",
            "engine": "runtime engines",
            "debug": "debug_collectives",
        }[mismatch]
        with torch.inference_mode(), pytest.raises((ValueError, RuntimeError), match=message):
            _runtime.Runtime(object(), 2 << 20, debug_collectives=debug)
        assert not created
    else:
        with torch.inference_mode():
            runtime = _runtime.Runtime(object(), 2 << 20, debug_collectives=debug)
        assert len(created) == 1
        assert runtime.debug_collectives is debug
        runtime.close()
