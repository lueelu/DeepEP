"""Check the host placement of an EP group before constructing a Buffer."""

import sys
from unittest.mock import Mock

import pytest

from deep_ep import _machine


@pytest.fixture
def ep_group(monkeypatch):
    def configure(hosts):
        group = object()
        monkeypatch.setattr(_machine, "host_identity", lambda: hosts[0])

        def gather(actual_group, record):
            assert actual_group is group
            assert record["host"] == hosts[0]
            return [{**record, "host": host} for host in hosts]

        monkeypatch.setattr(_machine, "gather_records", gather)
        return group

    return configure


@pytest.mark.parametrize("kind", ["mesh_clos", "global_clos", "mesh_pcie"])
@pytest.mark.parametrize("automatic", [False, True])
def test_single_host_preserves_selection(monkeypatch, ep_group, kind, automatic):
    group = ep_group("A" * 8)
    local = {"machine_type": kind, "source": "rootinfo", "physical_device": 5}
    monkeypatch.setattr(_machine, "detect", lambda _: local if automatic else pytest.fail("unexpected detection"))
    expected = local if automatic else {"machine_type": kind, "source": "explicit"}
    assert _machine.select("auto" if automatic else kind, group) == expected


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize(
    "hosts,counts",
    [("AB", [1, 1]), ("AAAABBBB", [4, 4]), ("AB" * 4, [4, 4]), ("A" * 8 + "B" * 8, [8, 8]), ("AABC", [2, 1, 1])],
)
def test_cross_host_mesh_pcie_is_rejected(monkeypatch, ep_group, automatic, hosts, counts):
    group = ep_group(hosts)
    monkeypatch.setattr(_machine, "detect", lambda _: {"machine_type": "mesh_pcie", "source": "rootinfo"})
    with pytest.raises(ValueError, match="cross-host EP") as error:
        _machine.select("auto" if automatic else "mesh_pcie", group)
    assert f"ranks_per_host={counts}" in str(error.value)


@pytest.mark.parametrize("api_name", ["Buffer", "ElasticBuffer"])
def test_cross_host_mesh_pcie_fails_before_backend_construction(monkeypatch, ep_group, api_name):
    import deep_ep
    from deep_ep import buffer as legacy
    from deep_ep.backends import global_clos, mesh_pcie
    from deep_ep.buffers import elastic

    def unexpected(*args, **kwargs):
        pytest.fail("attempted backend construction for a cross-host EP group")

    monkeypatch.setattr(legacy, "require_native", lambda _: None)
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    monkeypatch.setattr(global_clos, "buffer_class", unexpected)
    monkeypatch.setattr(mesh_pcie, "buffer_class", unexpected)
    public = getattr(deep_ep, api_name)
    monkeypatch.setattr(public.__bases__[0], "__init__", unexpected)
    with pytest.raises(ValueError, match="cross-host EP"):
        public(ep_group("AAAABBBB"), machine_type="mesh_pcie")


@pytest.mark.parametrize("mode,board", [("auto", 0x03), ("auto", 0x07), ("mesh_clos", None), ("pod", None)])
def test_cross_host_pod_uses_mesh_elastic_buffer(monkeypatch, ep_group, mode, board):
    import deep_ep

    group = ep_group("A" * 8 + "B" * 8)
    probes, calls = [], []

    def detect(_):
        if mode != "auto":
            pytest.fail("explicit backend triggered auto detection")
        probes.append("detect")
        return {"machine_type": "mesh_clos", "source": "dcmi_board_rule", "physical_device": 5, "board": board}

    public = deep_ep.ElasticBuffer
    monkeypatch.setattr(sys.modules[public.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "detect", detect)
    monkeypatch.setattr(_machine, "physical_device", lambda: pytest.fail("unexpected physical device query"))
    monkeypatch.setattr(_machine, "board_id", lambda _: pytest.fail("unexpected extra board query"))
    monkeypatch.setattr(public.__bases__[0], "__init__", lambda self, *args, **kw: calls.append((args, kw)))
    buffer = public(group, machine_type=mode)
    assert calls == [((group,), {})]
    assert probes == (["detect"] if mode == "auto" else [])
    assert buffer.machine_type == "mesh_clos"
    assert buffer.machine_selection["cross_host"] is True
    assert buffer.machine_selection["ranks_per_host"] == [8, 8]


@pytest.mark.parametrize(
    "hosts,counts,rank_hosts",
    [
        ("AAAABBBB", [4, 4], (0,) * 4 + (1,) * 4),
        ("AB" * 8, [8, 8], (0, 1) * 8),
        ("A" * 8 + "B" * 5 + "C" * 3, [8, 5, 3], (0,) * 8 + (1,) * 5 + (2,) * 3),
        ("A" * 16 + "B" * 16, [16, 16], (0,) * 16 + (1,) * 16),
        ("BCABACBB", [4, 2, 2], (0, 1, 2, 0, 2, 1, 0, 0)),
    ],
)
def test_cross_host_pod_keeps_backend_for_any_rank_order(monkeypatch, ep_group, hosts, counts, rank_hosts):
    group = ep_group(hosts)
    gather = Mock(wraps=_machine.gather_records)
    monkeypatch.setattr(_machine, "gather_records", gather)
    selection = _machine.select("pod", group)
    assert selection.pop("rank_hosts", None) == rank_hosts
    assert selection == {
        "machine_type": "mesh_clos",
        "source": "explicit",
        "cross_host": True,
        "ranks_per_host": counts,
    }
    gather.assert_called_once()


@pytest.mark.parametrize("api_name", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("hosts,counts", [("AAAABBBB", [4, 4]), ("AABC", [2, 1, 1])])
def test_cross_host_global_clos_constructs_udma_backend(monkeypatch, ep_group, api_name, hosts, counts):
    import deep_ep
    from deep_ep.backends import global_clos

    public = getattr(deep_ep, api_name)
    group = ep_group(hosts)
    monkeypatch.setattr(sys.modules[public.__module__], "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "detect", lambda _: {"machine_type": "global_clos", "source": "rootinfo"})

    class Backend:
        def __init__(self, *args, **kwargs):
            assert args == (group,)
            assert kwargs == {"transport": "udma"}

    def buffer_class(name):
        assert name == api_name
        return Backend

    monkeypatch.setattr(global_clos, "buffer_class", buffer_class)
    buffer = public(group)
    assert isinstance(buffer, Backend)
    assert buffer.machine_type == "global_clos"
    assert buffer.machine_selection["cross_host"] is True
    assert buffer.machine_selection["ranks_per_host"] == counts


@pytest.mark.parametrize("hosts", [("A", "A", "B", "B"), (None,) * 4, ("A", "A", "B", None)])
def test_global_clos_does_not_require_an_extra_host_collective(monkeypatch, ep_group, hosts):
    import deep_ep
    from deep_ep.backends import global_clos

    group = ep_group(hosts)
    gather = Mock(wraps=_machine.gather_records)
    identity = Mock(side_effect=OSError("boot ID unavailable")) if hosts[0] is None else Mock(return_value=hosts[0])
    monkeypatch.setattr(_machine, "host_identity", identity)
    monkeypatch.setattr(_machine, "gather_records", gather)
    monkeypatch.setattr(sys.modules[deep_ep.ElasticBuffer.__module__], "require_native", lambda _: None)

    class Backend:
        def __init__(self, group, transport):
            assert transport == "udma"
            assert _machine.placement_hosts(group) == ()

    monkeypatch.setattr(global_clos, "buffer_class", lambda _: Backend)
    buffer = deep_ep.ElasticBuffer(group, machine_type="global_clos")
    if None in hosts:
        assert "cross_host" not in buffer.machine_selection
    else:
        assert buffer.machine_selection["ranks_per_host"] == [2, 2]
    identity.assert_called_once()
    gather.assert_called_once()
    assert _machine.placement_hosts(group) == ()


def test_nested_construction_restores_placement_after_error(monkeypatch):
    import deep_ep

    outer, inner = object(), object()
    public = deep_ep.ElasticBuffer
    monkeypatch.setattr(sys.modules[public.__module__], "require_native", lambda _: None)

    def gather(group, record):
        hosts = "AABB" if group is outer else "ABAB"
        return [{**record, "host": host} for host in hosts]

    def initialize(self, group):
        if group is inner:
            assert _machine.placement_hosts(outer) == ()
            assert _machine.placement_hosts(inner) == (0, 1, 0, 1)
            raise RuntimeError("inner initialization failed")
        assert _machine.placement_hosts(outer) == (0, 0, 1, 1)
        with pytest.raises(RuntimeError, match="inner initialization failed"):
            public(inner, machine_type="pod")
        assert _machine.placement_hosts(outer) == (0, 0, 1, 1)

    monkeypatch.setattr(_machine, "host_identity", lambda: "A")
    monkeypatch.setattr(_machine, "gather_records", gather)
    monkeypatch.setattr(public.__bases__[0], "__init__", initialize)
    public(outer, machine_type="pod")
    assert _machine.placement_hosts(outer) == ()


def test_host_query_error_is_exchanged(monkeypatch):
    def failed():
        raise OSError("boot ID unavailable")

    def gather(group, record):
        assert "boot ID unavailable" in record["error"]
        return [record]

    monkeypatch.setattr(_machine, "host_identity", failed)
    monkeypatch.setattr(_machine, "gather_records", gather)
    with pytest.raises(RuntimeError, match="collectively.*boot ID unavailable"):
        _machine.select("mesh_clos", object())


def test_explicit_rank_world_without_ep_group_keeps_upstream_init(monkeypatch):
    import deep_ep
    from deep_ep.buffers import elastic

    calls = []
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    monkeypatch.setattr(_machine, "host_identity", lambda: pytest.fail("unexpected host lookup"))
    monkeypatch.setattr(_machine, "gather_records", lambda *_: pytest.fail("unexpected EP collective"))
    monkeypatch.setattr(deep_ep.ElasticBuffer.__bases__[0], "__init__", lambda self, **kw: calls.append(kw))
    buffer = deep_ep.ElasticBuffer(rank=0, world_size=8, machine_type="mesh_clos")
    assert calls == [{"rank": 0, "world_size": 8}]
    assert buffer.machine_selection == {"machine_type": "mesh_clos", "source": "explicit"}


def test_cross_host_mesh_v1_preserves_resource_constructor(monkeypatch, ep_group):
    import deep_ep
    from deep_ep import buffer as legacy
    from deep_ep.backends.mesh_clos import buffer as mesh

    group = ep_group("AB")
    runtime = Mock()
    runtime.return_value.closed = True
    monkeypatch.setattr(legacy, "require_native", lambda _: None)
    monkeypatch.setattr(mesh, "require_native", lambda _: None)
    monkeypatch.setattr(mesh, "Runtime", runtime)

    buf = deep_ep.Buffer(group, machine_type="mesh_clos", num_scaleup_bytes=4 << 20, explicitly_destroy=True)
    assert buf.machine_selection["cross_host"] is True
    assert buf.machine_selection["rank_hosts"] == (0, 1)
    with pytest.raises(NotImplementedError, match="single-domain MTE"):
        deep_ep.Buffer(None, comm=group, machine_type="mesh_clos", explicitly_destroy=True)
    runtime.assert_called_once_with(group, 4 << 20)


@pytest.mark.parametrize("combine_only", [False, True])
@pytest.mark.parametrize("machine,jit_enabled", [("pod", True), ("auto", False)])
@pytest.mark.parametrize(
    "host_layout,route_error",
    [
        ("AAAA", ""),
        ("ABAC", ""),
        ("A" * 8 + "B" * 8, ""),
        ("A" * 8 + "B" * 8, "missing MTE"),
        ("A" * 8 + "BC" * 4, "missing Clos"),
    ],
)
def test_mesh_runtime_uses_ep_rank_order(
    monkeypatch, ep_group, combine_only, machine, jit_enabled, host_layout, route_error
):
    pytest.importorskip("torch")
    import torch.distributed as dist
    from types import SimpleNamespace
    import deep_ep
    from deep_ep import _runtime
    from deep_ep.backends.mesh_clos import elastic

    group = ep_group(host_layout)
    monkeypatch.setattr(_machine, "detect", lambda _: {"machine_type": "mesh_clos", "source": "test"})
    world = len(host_layout)
    close, abort = Mock(), Mock()
    if route_error == "missing MTE":
        abort.side_effect = RuntimeError("SHMEM cleanup failed")
    runtime = Mock(
        return_value=SimpleNamespace(
            peer_access_error="", ht_route_check_pending=not combine_only, close=close, abort_initialization=abort
        )
    )
    combine = Mock(return_value=runtime.return_value)
    native = SimpleNamespace(
        dispatch_jit_enabled=jit_enabled,
        next_instance_id=lambda: 0,
        instance_unique_id=lambda: [0] * 128,
        runtime_busy=lambda: False,
        Runtime=runtime,
        create_combine_runtime=combine,
    )
    for module in (sys.modules[deep_ep.ElasticBuffer.__module__], elastic, _runtime):
        monkeypatch.setattr(module, "require_native", lambda _: native)
    monkeypatch.setattr(_runtime, "rank_and_world", lambda *args: (0, world))
    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://127.0.0.1:18181")
    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "npu_api", lambda: SimpleNamespace(current_device=lambda: 0, Stream=Mock()))
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(dist, "all_gather", lambda peers, local, group: [peer.copy_(local) for peer in peers])
    monkeypatch.setattr(dist, "all_gather_object", lambda out, value, group: out.__setitem__(0, value))
    admission = Mock(return_value=[""] * (world - 1) + [route_error])
    monkeypatch.setattr(_runtime, "gather_records", admission)
    args = dict(
        group=group, machine_type=machine, num_bytes=2 << 20, explicitly_destroy=True, combine_only=combine_only
    )
    if route_error:
        # Rank 0 must call abort_initialization() when rank 15 reports an error, even if its own checks passed.
        with pytest.raises(RuntimeError, match=f"EP rank 15: {route_error}") as raised:
            deep_ep.ElasticBuffer(**args)
        if abort.side_effect:
            assert "SHMEM cleanup failed" in raised.value.__notes__[0]
        abort.assert_called_once()
        close.assert_not_called()
    else:
        buffer = deep_ep.ElasticBuffer(**args)
        assert buffer.machine_type == "mesh_clos"
        assert buffer._runtime.ht_route_check_pending == (host_layout != "AAAA" and not combine_only)
        buffer.destroy()
        close.assert_called_once()
        abort.assert_not_called()
    call = combine if combine_only else runtime
    call.assert_called_once()
    if host_layout == "AAAA":
        assert len(call.call_args.args) == 8
        admission.assert_not_called()
    else:
        assert call.call_args.args[8] == tuple(ord(host) - ord("A") for host in host_layout)
        admission.assert_called_once_with(group, "")
    assert _machine.placement_hosts(group) == ()
    assert not _runtime._OWNERS
