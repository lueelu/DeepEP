# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""One internal MegaMoE resource owner for MTE and URMA backends."""

from deep_ep._runtime import Runtime
from deep_ep._store import StoreGroup


class _MegaRuntime(Runtime):
    _megamoe = True

    def __init__(self, group, capacity, timeout=120, *, backend="mte"):
        self._megamoe_backend = backend
        super().__init__(group, capacity, timeout)

    def _host_collective(self, operation, prepare=None):
        try:
            return super()._host_collective(operation, prepare)
        except Exception as exc:
            if isinstance(self.group, StoreGroup):
                self.group.abort(exc)
            raise
