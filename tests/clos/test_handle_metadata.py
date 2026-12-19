"""Check Direct handle ownership and routing metadata with CPU tensors."""

from contextlib import nullcontext
import inspect
from types import SimpleNamespace
import weakref

import pytest


def test_direct_handle_omits_redundant_route_tables():
    pytest.importorskip("torch")
    from deep_ep.backends.direct.elastic import EPHandle

    for field in ("recv_src_metadata", "dst_buffer_slot_idx"):
        assert field not in inspect.signature(EPHandle).parameters
        assert not hasattr(EPHandle, field)


@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_dispatch_releases_receive_indices_while_handle_lives(monkeypatch, expand, asynchronous):
    torch = pytest.importorskip("torch")
    from deep_ep.backends.direct import elastic

    monkeypatch.setenv("DEEPEP_CLOS_DISPATCH_HOST_ENTRY", "1")
    monkeypatch.setattr(elastic, "load_native_module", lambda: SimpleNamespace(dispatch_host_entry_version=1))
    monkeypatch.setattr(elastic, "_use_comm_stream", lambda stream: nullcontext())
    monkeypatch.setattr(elastic, "_try_record_event", lambda stream: SimpleNamespace(current_stream_wait=lambda: None))

    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    topk = torch.tensor([[0, 2], [3, 1]], dtype=elastic.topk_idx_t)
    mapping = torch.tensor([[0, -1], [-1, 1]], dtype=torch.int32)
    receive_ref = None

    def fresh(*args):
        nonlocal receive_ref
        args[-1].copy_(topk)
        received = mapping.to(topk.dtype, copy=True)
        receive_ref = weakref.ref(received)
        layout = (None, None, None, torch.arange(2, dtype=torch.int32), None, None)
        return (x, None, received, None, [1, 1], *layout), [None, None, None, None], None

    # Use the real dispatch wrapper and EventOverlap with CPU stand-ins for device calls.
    buffer = object.__new__(elastic.ElasticBuffer)
    buffer._destroyed, buffer.explicitly_destroy = False, True
    buffer._handle_token = object()
    buffer._native = SimpleNamespace(
        intranode_dispatch_from_topk=fresh,
        permute=lambda *args: (x, None, None, None, None, mapping),
    )
    buffer._communication_stream = buffer._udma_auto_policy = None
    buffer._udma_config = elastic.Config(32)
    buffer.transport, buffer._udma_schedule = "udma", "peer"
    buffer.num_ranks, buffer.num_device_aiv, buffer.num_bytes = 2, 64, 128 << 20
    buffer.num_max_tokens_per_rank, buffer.hidden, buffer.num_topk = 2, 128, 2
    buffer.use_fp8_dispatch = buffer._fused_layout_notify = buffer._use_early_single_source_combine = False
    buffer._unpermute_pipeline_chunk_tokens = 0
    _, recv_idx, _, handle, event = buffer.dispatch(
        x,
        topk_idx=topk,
        num_experts=4,
        do_expand=expand,
        allocate_on_comm_stream=True,
        async_with_compute_stream=asynchronous,
    )
    if expand:
        assert recv_idx is None and handle._permute_layout[2] is mapping
    else:
        assert recv_idx is receive_ref() and torch.equal(recv_idx, mapping)
    del recv_idx
    if asynchronous:
        if not expand:
            assert receive_ref() is not None  # Protected until the consumer waits.
        event.current_stream_wait(release_handle=True)
    assert receive_ref() is None
    assert torch.equal(handle.topk_idx, topk)
    assert not hasattr(handle, "recv_src_metadata")
    assert not hasattr(handle, "dst_buffer_slot_idx")
    assert not hasattr(handle, "cached_recv_src_metadata_before_sort")
    assert not hasattr(handle, "_recv_topk_idx") and not hasattr(handle, "_recv_topk_version")


@pytest.mark.parametrize("tokens", [0, 13])
@pytest.mark.parametrize("api", ["v1", "v2"])
def test_peer_dispatch_route_views(tokens, api):
    torch = pytest.importorskip("torch")
    from deep_ep.backends.direct.buffer import _dispatch_route_tensors
    from tests.clos.common import _assert_dispatch_route_storage

    class V1Handle(tuple):
        pass

    args = SimpleNamespace(ep_size=3, num_channels=10, num_tokens=tokens)
    # Rank and channel prefixes end at int32 offsets 9, 46 and 78.
    plan_start, combine_start = (120, 360) if tokens else (80, 80)
    storage = torch.empty(combine_start + 38, dtype=torch.int32)
    layout = (
        storage[:9].view(3, 3),
        storage[16:46].view(3, 10),
        storage[48:78].view(3, 10),
        torch.empty(2, dtype=torch.int32),
        torch.empty((tokens, 3), dtype=torch.bool),
        storage[80 : 80 + 3 * tokens].view(tokens, 3),
    )
    handle = V1Handle(layout) if api == "v1" else SimpleNamespace(_dispatch_layout=layout)
    handle._dispatch_plan = storage[plan_start:combine_start].view(3, 10, 8 if tokens else 0)
    handle._combine_plan = storage[combine_start:]
    assert _assert_dispatch_route_storage(handle, args) == storage.data_ptr()
    # One registration covers all six views. An independent legacy Combine
    # plan still needs its own registration on every new consumer stream.
    views = _dispatch_route_tensors(layout, handle._dispatch_plan, handle._combine_plan)
    assert views == (layout[0], layout[3], layout[4])
    separate = handle._combine_plan.clone()
    assert _dispatch_route_tensors(layout, handle._dispatch_plan, separate) == (*views, separate)
    for invalid in (separate, storage[:38]):
        handle._combine_plan = invalid
        with pytest.raises(AssertionError, match="combine plan"):
            _assert_dispatch_route_storage(handle, args)
