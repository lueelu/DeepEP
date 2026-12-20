# Copyright (c) 2026, Lu Lu
"""One EP64 SHMEM runtime for serial W4 Hybrid LL and A8W8 MTE layers."""

from . import api
from .ll_a8 import LlA8
from .validation import collective_check


class _LayerBuffer(api.SymmBuffer):
    _ll_view = True

    def destroy(self):
        raise RuntimeError("Release the mixed_ll owner after the last layer")


class MixedLL:
    """The three views share the runtime and stream. Inputs, plans and Combine banks are disjoint."""

    def __init__(self, group, experts, capacity, topk, hidden, intermediate, shared, ranks_per_node, timeout):
        shape = group, experts, capacity, topk, hidden, intermediate
        common = dict(ranks_per_node=ranks_per_node, timeout=timeout)
        hybrid = dict(**common, combine_transport="hybrid", hybrid_ll=True, route_weight_before_quant=True)
        self.a4w4 = _LayerBuffer(*shape, shared, "fp4xfp4", **hybrid)
        self.a8w4 = _LayerBuffer(*shape, shared, "fp8xfp4", **hybrid)
        self.a8w8 = _LayerBuffer(*shape, 0, "fp8xfp8", **common, combine_transport="mte")
        self._layers = (self.a4w4, self.a8w4, self.a8w8)
        self._lock = self.a4w4._lock
        sizes = tuple(layer._mte_symm_bytes for layer in self._layers)
        total = sum(sizes)
        error = None
        if any(size <= 0 or size % (2 << 20) for size in sizes) or total > 1 << 30:
            error = f"Invalid EP64 mixed LL symmetric heap partition {sizes}"
        collective_check(group, "mixed LL heap", error, sizes)

        # CTP registrations live outside the MTE heap. Register the two W4
        # views collectively in a fixed order, with distinct epochs and queues.
        self._runtime = api._MegaRuntime(group, total, timeout)
        offset = 0
        for layer, size in zip(self._layers, sizes):
            layer._runtime = self._runtime
            layer._lock = self._lock
            layer._ll_heap_offset = offset
            offset += size
        try:
            for layer in (self.a4w4, self.a8w4):
                layer._ll_a8 = LlA8(layer, api._extension())
        except BaseException:
            self.destroy()
            raise

    @property
    def symmetric_buffer_bytes(self):
        return self._runtime.native.capacity + sum(
            layer._ll_a8.transport.buffer.numel() for layer in self._layers if layer._ll_a8 is not None
        )

    def prepare(self, bs):
        """Prepare all three views collectively, once per BS before use."""
        for layer in self._layers:
            layer.prepare(bs)
        return self

    def destroy(self):
        """Drain the common work stream before retiring any window or plan."""
        with self._lock:
            if not self._runtime.closed:
                self._runtime.close()
                for layer in self._layers:
                    layer._clear_layer_resources()
