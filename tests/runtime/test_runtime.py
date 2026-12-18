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
@pytest.mark.parametrize("dynamic,jit_enabled", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("world,capacity", [(2, 8 << 30), (32, 2 << 20), (32, 8 << 30)])
def test_huge_page_option_reaches_native_factory(monkeypatch, kind, huge, dynamic, jit_enabled, world, capacity):
    calls, preloads = [], []

    def factory(*args):
        expected = []
        if jit_enabled and dynamic and "combine" not in kind:
            expected.append("ht")
            if world == 32:
                expected.append("ll")
        assert preloads == expected
        calls.append(args)
        return SimpleNamespace(close=lambda: None, barrier=lambda: None)

    from deep_ep import _jit

    monkeypatch.setattr(_jit, "initialize", lambda *args: None)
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
            shmem_dynamic_meta=dynamic,
            dispatch_jit_enabled=jit_enabled,
            preload_mesh_dispatch_jit=lambda: preloads.append("ht"),
            prepare_mesh_ll_dispatch_jit=lambda: preloads.append("ll"),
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
    monkeypatch.setenv("PMI_SIZE", str(world))
    runtime = _runtime.Runtime(
        None,
        capacity,
        udma=True,
        rank=0,
        world_size=world,
        bootstrap="mpi" if "mpi" in kind else "default",
        combine_only="combine" in kind,
        use_1g_huge_pages=huge,
    )
    assert len(calls) == 1 and calls[0][-1 if kind == "mpi" else -2] is huge
    assert runtime.use_1g_huge_pages is huge
    if kind != "mpi":
        assert calls[0][-1] == []
    runtime.close()


def test_dynamic_preload_import_error_reaches_group(monkeypatch):
    pytest.importorskip("torch")
    import torch.distributed as dist

    native = SimpleNamespace(
        shmem_dynamic_meta=True, runtime_busy=lambda: False, next_instance_id=lambda: 0, Runtime=None
    )
    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "require_native", lambda _: native)
    monkeypatch.setattr(_runtime, "rank_and_world", lambda *args: (0, 2))
    monkeypatch.setattr(_runtime, "npu_api", lambda: SimpleNamespace(current_device=lambda: 0))
    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://127.0.0.1:19091")
    monkeypatch.setitem(sys.modules, "deep_ep._jit", None)
    monkeypatch.setattr(dist, "get_backend", lambda _: "gloo")

    def gather(peers, local, group):
        peers[0].copy_(local)
        peers[1].copy_(local)
        peers[1][3] = 0

    monkeypatch.setattr(dist, "all_gather", gather)
    with pytest.raises(RuntimeError, match=r"preload failed on ranks \[0\] before SHMEM") as failed:
        _runtime.Runtime(object(), 2 << 20, udma=True)
    assert isinstance(failed.value.__cause__, ImportError)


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


@pytest.mark.parametrize(
    "mismatch",
    [
        None,
        "capacity",
        "timeout",
        "endpoint",
        "busy",
        "engine",
        "debug",
        "preload_peer",
        "dispatch_mode",
        "metadata_mode",
        "instance",
        "megamoe_backend",
    ],
)
@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("instance_id,dynamic", [(0, False), (0, True), (1, False), (1, True)])
def test_bootstrap_without_host_device_checks(monkeypatch, mismatch, debug, instance_id, dynamic):
    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://xxx.xxx.xxx.xxx:xxxxx")
    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "rank_and_world", lambda *args: (0, 2))
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    created = []
    native = SimpleNamespace(
        next_instance_id=lambda: instance_id,
        shmem_dynamic_meta=dynamic,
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
        assert local.tolist()[3:] == [0, 256 * instance_id + 128 * int(dynamic) + 16 * int(debug)]
        assert not torch.is_inference(local)
        with torch.inference_mode(False):
            peers[0].copy_(local)
            peers[1].copy_(local)
            if mismatch:
                index = {
                    "capacity": 0,
                    "timeout": 1,
                    "endpoint": 2,
                    "busy": 3,
                    "engine": 4,
                    "debug": 4,
                    "preload_peer": 3,
                    "dispatch_mode": 3,
                    "metadata_mode": 4,
                    "instance": 4,
                    "megamoe_backend": 4,
                }[mismatch]
                peers[1][index] ^= {
                    "debug": 16,
                    "preload_peer": 2,
                    "dispatch_mode": 4,
                    "metadata_mode": 128,
                    "instance": 256,
                    "megamoe_backend": 64,
                }.get(mismatch, 1)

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
            "preload_peer": r"preload failed on ranks \[1\] before SHMEM",
            "dispatch_mode": "Dispatch JIT build mode",
            "metadata_mode": "SHMEM metadata mode",
            "instance": "runtime engines",
            "megamoe_backend": "runtime engines",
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
