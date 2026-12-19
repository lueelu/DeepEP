"""Host checks for the Direct EPHandle projections using real PyTorch tensors."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("expand", [False, True])
@pytest.mark.parametrize("world", [4, 512])
def test_lazy_handle_routes(expand, world):
    torch = pytest.importorskip("torch")
    from deep_ep.backends.direct.elastic import EPHandle

    # Two channels, two experts per rank. Include a masked lane, duplicates,
    # a high peer, empty source ranks and one unused fixed-capacity row.
    topk = torch.tensor([[0, 1, 2], [0, 2 * world - 1, -1], [2, 5, 3], [-1, 1, -1]])
    head = torch.full((4, world), -1, dtype=torch.int32)
    head[0, 0] = head[0, 1] = head[1, world - 1] = 0
    head[1, 0] = 1
    head[2, 1] = head[2, 2] = head[3, 0] = 0
    ends = torch.zeros((world, 2), dtype=torch.int32)
    ends[0], ends[1], ends[2], ends[-1] = torch.tensor([[2, 3], [1, 2], [0, 1], [1, 1]])
    prefix = torch.full((world,), 3, dtype=torch.int32)
    prefix[:3] = torch.tensor([0, 2, 2])
    source = torch.tensor([3, 0, 1, 999], dtype=torch.int32)
    handle = EPHandle(expand, 2 * world, 1, 4, 8, topk, 4, 0, [], prefix, None, None, None, None, None, None)
    handle._buffer_token = object()
    handle._buffer_owner = SimpleNamespace(rank=1)
    handle._dispatch_layout = (None, ends, None, source, None, head)
    routes = torch.tensor([[-1, 0, 2], [1, -1, -1], [-1, -1, 3], [-1, -1, -1]], dtype=torch.int32)
    handle._permute_layout = (None, None, routes, []) if expand else None
    handle._recv_topk_idx = None if expand else routes.long()
    handle._recv_topk_version = None if expand else handle._recv_topk_idx._version

    assert "recv_src_metadata" not in vars(handle) and "dst_buffer_slot_idx" not in vars(handle)
    slots = handle.dst_buffer_slot_idx
    assert slots.dtype == torch.int32 and slots.tolist() == [[4, -1, 4], [5, 4, -1], [5, 4, -1], [-1, 6, -1]]
    assert handle.dst_buffer_slot_idx is slots and "recv_src_metadata" not in vars(handle)
    meta = handle.recv_src_metadata
    assert meta.dtype == torch.int32 and meta[:, :2].tolist() == [[7, 4], [4, 3], [13, 11], [-1, -1]]
    assert torch.equal(meta[:, 2:], routes if expand else torch.full_like(routes, -1))
    assert handle.recv_src_metadata is meta

    if not expand:
        # Mutating the returned indices must not silently change the projection.
        handle._recv_topk_idx.fill_(-1)
        assert handle.recv_src_metadata is meta
        del handle.recv_src_metadata
        with pytest.raises(ValueError, match="recv_topk_idx"):
            _ = handle.recv_src_metadata
