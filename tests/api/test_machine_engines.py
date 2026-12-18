"""Public machine policy reaches the native engine without an override path."""

import inspect
from types import SimpleNamespace

import pytest

from deep_ep import _machine


@pytest.fixture
def public_runtime(monkeypatch, api):
    dist = pytest.importorskip("torch.distributed")
    import deep_ep
    from deep_ep.backends import mesh_pcie as _card_adapter
    from deep_ep import buffer as legacy
    from deep_ep.buffers import elastic
    from deep_ep.backends.direct import buffer as source_v1, elastic as source_v2
    from deep_ep.utils import kernel_trace

    calls = []
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    trace_native = SimpleNamespace(
        dispatch_jit_enabled=False, get_shmem_bootstrap=lambda key: (0, []), get_shmem_unique_id=lambda: [1]
    )

    def host_identity():
        calls.append(("host",))
        return "one-host"

    def gather(ep_group, record):
        assert ep_group is group
        assert isinstance(record, dict) and "selection" in record, "unexpected host placement collective"
        calls.append(("selection",))
        return [record] * group.size()

    monkeypatch.setattr(_machine, "host_identity", host_identity)
    monkeypatch.setattr(_machine, "gather_records", gather)
    monkeypatch.setattr(_card_adapter, "gather_records", lambda _, errors: [errors, errors])
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    monkeypatch.setattr(legacy, "require_native", lambda _: None)

    class Native:
        def __init__(self, *args):
            assert len(args) == 22
            assert args[20] is False
            assert args[21] == 600
            assert args[19] is False
            assert type(args[16]) is int and args[16] in (1, 2)
            assert type(args[17]) is bool and args[17] == (args[3] == "udma")
            assert isinstance(args[18], str) and bool(args[18]) == args[17]
            self.rank_group, self.qp_plans = args[13], args[18]
            calls.append(("native", args[3]))

        def mte_mapping_errors(self):
            calls.append(("mapping",))
            return []

        def num_device_aiv(self):
            return 64

    prepare_bootstrap = source_v1._prepare_shmem_bootstrap

    def bootstrap(*args, **kwargs):
        calls.append(("bootstrap", args[5]))
        if args[5] == "udma":
            assert kwargs["udma_auto_options"][0] == "clos-v10"
        return prepare_bootstrap(*args, **kwargs)

    def attach_trace_session(native, trace_group, rank, ep_size, all_gather, *, comm=None):
        assert native is trace_native
        assert trace_group is group and comm is None
        assert (rank, ep_size) == (group.rank(), group.size())
        assert all_gather is source_v1._bootstrap_all_gather
        calls.append(("trace",))
        return None, None

    def gather_bootstrap(out, value, group):
        out[:] = [value] * len(out)
        if value is None:  # UID broadcast on a nonzero rank.
            assert group.rank() != 0
            out[0] = ([1], None)

    # The installed AOT extension controls Dispatch, even if the build flag was changed afterwards.
    monkeypatch.setenv("DEEPEP_DISPATCH_JIT", "ON")
    monkeypatch.setenv("DEEPEP_TRACE_RECORDER_ENABLE", "1")
    monkeypatch.setenv("DEEPEP_TRACE_DIR", "unused")
    monkeypatch.setattr(kernel_trace, "attach_trace_session", attach_trace_session)
    monkeypatch.setattr(source_v1, "_is_capturing", lambda: False)
    monkeypatch.setattr(dist, "all_gather_object", gather_bootstrap)
    for module in (source_v1, source_v2):
        monkeypatch.setattr(module, "get_native_class", lambda _: Native)
        monkeypatch.setattr(module, "load_native_module", lambda: trace_native)
        monkeypatch.setattr(module, "_prepare_shmem_bootstrap", bootstrap)
        monkeypatch.setattr(module, "get_global_comm_stream", lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(source_v2, "_validate_group_consensus", lambda *args: None)
    monkeypatch.setattr(source_v2.ElasticBuffer, "barrier", lambda *args, **kw: calls.append(("barrier",)))
    return deep_ep, group, calls


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("machine,engine", [("global_clos", "udma"), ("mesh_pcie", "mte")])
@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("environment", ["mte", "udma", "invalid"])
@pytest.mark.parametrize(
    "legacy", [{}, *({"transport": value} for value in (None, "auto", "mte", "udma", "roce", "invalid"))]
)
def test_machine_fixes_engine_before_bootstrap(
    public_runtime, monkeypatch, api, machine, engine, automatic, environment, legacy
):
    package, group, calls = public_runtime
    detections = []

    def detect(_):
        detections.append(True)
        return {"machine_type": machine, "source": "test"}

    monkeypatch.setattr(_machine, "detect", detect)
    monkeypatch.setenv("ASCEND_DEEPEP_TRANSPORT", environment)
    cls = getattr(package, api)
    assert "transport" not in inspect.signature(cls).parameters
    instance = cls(group, machine_type="auto" if automatic else machine, num_bytes=128 * 1024 * 1024, **legacy)
    try:
        assert detections == ([True] if automatic else [])
        assert instance.machine_type == machine and instance.transport == engine
        if machine == "global_clos":
            policy = instance._udma_auto_policy
            assert (policy.peers_per_worker, policy.workers_per_peer, policy.wqes_per_visit) == (1, 2, 8)
            assert policy.config(20).num_aiv == 20
        else:
            assert instance._udma_auto_policy is None
        assert calls == (
            [("host",), ("selection",), ("bootstrap", engine), ("native", engine)]
            + ([("mapping",)] if machine == "mesh_pcie" else [])
            + ([("barrier",)] if api == "ElasticBuffer" else [])
            + ([("trace",)] if machine == "global_clos" else [])
        )
    finally:
        # CPU doubles own no native resources.
        instance._destroyed = True


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize(
    "host_sizes,cores,operation,group_field,schedule",
    [((1, 2, 1), 8, "dispatch", 4, [1, 1, 2, 32]), ((8, 8, 8, 8), 32, "weighted", 16, [4, 1, 1, 32])],
)
def test_global_clos_auto_resources_ignore_rank_placement(
    public_runtime, monkeypatch, api, host_sizes, cores, operation, group_field, schedule
):
    package, group, _ = public_runtime
    ep = sum(host_sizes)
    rank = 0
    group.rank = lambda: rank
    group.size = lambda: ep
    for local_size in host_sizes:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_size))
        for local_rank in range(local_size):
            monkeypatch.setenv("LOCAL_RANK", str(local_rank))
            buf = getattr(package, api)(group, machine_type="global_clos", num_bytes=128 << 20)
            try:
                policy = buf.udma_auto_policy
                assert buf.udma_ranks_per_group == buf._native.rank_group == group_field
                assert buf._native.qp_plans == policy.reservation_spec()
                if api == "ElasticBuffer":
                    plan = policy.for_launch(cores, 5632, operation, bf16=True)
                    assert plan.native_plan()[2:7] == [group_field, *schedule]
            finally:
                buf._destroyed = True
            rank += 1


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("value", [None, "auto", "mte", "udma", "roce", "invalid"])
def test_legacy_transport_does_not_reach_pod_constructor(public_runtime, monkeypatch, api, automatic, value):
    package, group, calls = public_runtime
    monkeypatch.setattr(_machine, "detect", lambda _: {"machine_type": "mesh_clos", "source": "test"})
    cls = getattr(package, api)

    def initialize(self, *args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(cls.__bases__[0], "__init__", initialize)
    instance = cls(group, machine_type="auto" if automatic else "mesh_clos", transport=value, explicitly_destroy=True)
    assert instance.machine_type == "mesh_clos"
    assert calls == [("host",), ("selection",), ((group,), {"explicitly_destroy": True})]
