"""Check Direct handle ownership and destination slots with CPU tensors."""

from contextlib import nullcontext
from types import SimpleNamespace
import weakref

import pytest


@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("world", [4, 512])
def test_lazy_handle_routes(expand, world):
    torch = pytest.importorskip("torch")
    from deep_ep.backends.direct.elastic import EPHandle

    # Two channels, two experts per rank. Include a masked lane, duplicates,
    # a high peer, and a repeated destination in the second channel.
    topk = torch.tensor([[0, 1, 2], [0, 2 * world - 1, -1], [2, 5, 3], [-1, 1, -1]])
    head = torch.full((4, world), -1, dtype=torch.int32)
    head[0, 0] = head[0, 1] = head[1, world - 1] = 0
    head[1, 0] = 1
    head[2, 1] = head[2, 2] = head[3, 0] = 0
    ends = torch.zeros((world, 2), dtype=torch.int32)
    ends[0], ends[1], ends[2], ends[-1] = torch.tensor([[2, 3], [1, 2], [0, 1], [1, 1]])
    handle = EPHandle(expand, 2 * world, 1, 4, 8, topk, 4, 0, [], None, None, None, None, None, None)
    handle._buffer_token = object()
    handle._buffer_owner = SimpleNamespace(rank=1)
    handle._dispatch_layout = (None, ends, None, None, None, head)

    assert "dst_buffer_slot_idx" not in vars(handle)
    slots = handle.dst_buffer_slot_idx
    assert slots.dtype == torch.int32 and slots.tolist() == [[4, -1, 4], [5, 4, -1], [5, 4, -1], [-1, 6, -1]]
    assert handle.dst_buffer_slot_idx is slots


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
    assert not hasattr(handle, "cached_recv_src_metadata_before_sort")
    assert not hasattr(handle, "_recv_topk_idx") and not hasattr(handle, "_recv_topk_version")
