"""Host cancellation and collective replacement of direct-backend Buffers."""

from functools import wraps
from threading import RLock

from deep_ep._backend_lock import LOCK as _BOOTSTRAP_LOCK
from deep_ep.errors import NotifyWaitAborted


def remember_init(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        self._lifecycle_lock = RLock()
        self._host_wait_aborted = False
        method(self, *args, **kwargs)
        self._reinitialize_args = args
        self._reinitialize_kwargs = kwargs.copy()

    return wrapped


def exclusive(method):
    """Reject concurrent lifecycle/operation calls; permit same-thread nesting."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        lock = getattr(self, "_lifecycle_lock", None)
        if lock is None:
            # Also tolerate partial construction during interpreter cleanup.
            lock = self.__dict__.setdefault("_lifecycle_lock", RLock())
        if not lock.acquire(blocking=False):
            raise RuntimeError("Buffer has an active host call; abort its wait and join that call before teardown")
        try:
            return method(self, *args, **kwargs)
        finally:
            lock.release()

    return wrapped


def buffer_operation(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if getattr(self, "_host_wait_aborted", False):
            raise NotifyWaitAborted("Notify wait was aborted; reinitialize the Buffer before reuse")
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            # TorchScript can wrap native exceptions in torch.jit.Error.
            if "[DEEPEP_NOTIFY_WAIT_ABORTED]" in str(exc):
                self._host_wait_aborted = True
                raise NotifyWaitAborted(str(exc)) from exc
            raise

    return exclusive(wrapped)


class BufferLifecycle:
    def abort_host_wait(self) -> None:
        """Cancel mapped notify-count polling from another host thread.

        This is local and sticky until replacement. It does not stop device
        kernels, abort transfers, or interrupt SDK calls such as a blocking
        count readback. It takes no operation/bootstrap lock.
        """
        native = getattr(self, "_native", None)
        if getattr(self, "_destroyed", True) or native is None:
            raise RuntimeError("Buffer is destroyed")
        self._host_wait_aborted = True
        native.abort_host_wait()

    @exclusive
    def reinitialize(self):
        """Collectively destroy this Buffer and return a new one with the same arguments.

        All peers must participate, with no active calls, captured graphs or
        users of old SHMEM-backed outputs. Join any cancelled dispatch call
        first; device work must still complete normally. This does not support
        a dead peer or membership changes. Old handles belong to the old object.
        A teardown failure propagates without attempting construction.
        """
        from .buffer import _is_capturing

        if _is_capturing():
            raise RuntimeError("reinitialize Buffer outside NPU graph capture")
        if getattr(self, "_replacement_created", False):
            raise RuntimeError("Buffer was already replaced; use the returned Buffer")
        with _BOOTSTRAP_LOCK:
            self._destroy_for_reinitialize()
            replacement = type(self)(*self._reinitialize_args, **self._reinitialize_kwargs)
            # Public machine selection wraps the concrete constructor only on
            # the first creation. Preserve its identity on same-device rebuilds.
            if hasattr(self, "machine_type"):
                replacement.machine_type = self.machine_type
            if hasattr(self, "machine_selection"):
                replacement.machine_selection = dict(self.machine_selection)
            self._replacement_created = True
            return replacement
