"""Direct EP-peer implementation shared by Mesh+PCIe (MTE) and Global Clos (UDMA)."""

from __future__ import annotations

from ._native import get_native_class
from .buffer import Buffer, create_buffer_runtime as BufferRuntime
from .config import Config
from .dtypes import topk_idx_t
from .elastic import EPHandle, ElasticBuffer
from .event import EventHandle, EventOverlap
from deep_ep.token_layout import PermuteHandle
from .resources import Handle, Slot, SlotState


_NATIVE_EXPORTS = frozenset(("ShmemInstance",))


def __getattr__(name: str):
    if name in _NATIVE_EXPORTS:
        native_class = get_native_class(name)
        globals()[name] = native_class
        return native_class
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _NATIVE_EXPORTS)


__all__ = [
    "Config",
    "Buffer",
    "ElasticBuffer",
    "EPHandle",
    "topk_idx_t",
    "EventHandle",
    "EventOverlap",
    "PermuteHandle",
    "Handle",
    "Slot",
    "SlotState",
    "BufferRuntime",
    "ShmemInstance",
]
