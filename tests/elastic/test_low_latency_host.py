# Copyright (c) 2026, Lu Lu
# Modified by candy_cloud_fly 2026

"""CPU checks for LL Host contracts; these do not qualify device kernels."""

from types import SimpleNamespace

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


def test_store_counts_without_default_process_group():
    """The default LL launcher uses StoreGroup, including exact-row CPU sync."""
    import pytest
    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    from concurrent.futures import ThreadPoolExecutor
    from deep_ep._store import StoreGroup

    assert not dist.is_initialized()
    world, experts = 32, 384
    store = dist.HashStore()
    buffers = []
    for rank in range(world):
        group = StoreGroup(store, rank, world, prefix="ll-count-test", timeout=10)
        buffer = make_buffer(group)
        buffer._runtime.rank, buffer._runtime.world_size = rank, world
        buffers.append(buffer)

    # Each source routes 32 tokens to 8 distinct ranks; exercise consecutive
    # count exchanges and an uneven case with invalid/empty destination routes.
    rounds = [
        [torch.tensor([[(source + token + slot) % world * 12 + token % 12
                        for slot in range(8)] for token in range(32)])
         for source in range(world)],
        [torch.tensor([[0, (source % 2) * 12, -1, experts]]) for source in range(world)],
    ]
    with ThreadPoolExecutor(max_workers=world) as workers:
        for inputs in rounds:
            expected = [0] * world
            for indices in inputs:
                for expert in indices.flatten().tolist():
                    if 0 <= expert < experts:
                        expected[expert // 12] += 1
            futures = [workers.submit(buffer._notify_low_latency, indices, experts)
                       for buffer, indices in zip(buffers, inputs)]
            assert [future.result(timeout=15) for future in futures] == expected
    assert not dist.is_initialized()


def test_gloo_counts_still_use_process_group(tmp_path):
    import pytest
    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    from datetime import timedelta

    dist.init_process_group("gloo", init_method=(tmp_path / "gloo-store").as_uri(),
                            rank=0, world_size=1, timeout=timedelta(seconds=10))
    try:
        buffer = make_buffer(dist.group.WORLD)
        buffer._runtime.world_size = 1
        assert buffer._notify_low_latency(torch.tensor([[0, 1, -1, 2]]), 2) == 2
    finally:
        dist.destroy_process_group()
