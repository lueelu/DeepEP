"""Cancellation, local teardown and collective replacement of direct-backend Buffers."""

from contextlib import suppress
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
    """Serialize lifecycle calls only; callers must stop and join operations first."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        lock = getattr(self, "_lifecycle_lock", None)
        if lock is None:
            # Also tolerate partial construction during interpreter cleanup.
            lock = self.__dict__.setdefault("_lifecycle_lock", RLock())
        if not lock.acquire(blocking=False):
            raise RuntimeError("Another Buffer lifecycle call is active")
        try:
            return method(self, *args, **kwargs)
        finally:
            lock.release()

    return wrapped


def raise_if_notify_aborted(buffer, error):
    """Translate only cancellation; called from native dispatch exception exits."""
    # TorchScript can wrap native exceptions in torch.jit.Error.
    if "[DEEPEP_NOTIFY_WAIT_ABORTED]" in str(error):
        buffer._host_wait_aborted = True
        raise NotifyWaitAborted(str(error)) from error


class BufferLifecycle:
    def abort_host_wait(self) -> None:
        """Cancel mapped notify-count polling from another host thread.

        This is local and sticky until replacement. It does not stop device
        kernels, abort transfers, or interrupt SDK calls such as a blocking
        count readback. It takes no operation/bootstrap lock.
        Returning from the host wait does not establish device completion or
        guarantee that collective teardown can finish on every rank.
        """
        native = getattr(self, "_native", None)
        if getattr(self, "_destroyed", True) or native is None:
            raise RuntimeError("Buffer is destroyed")
        self._host_wait_aborted = True
        native.abort_host_wait()

    def _local_abort_incomplete(self):
        return getattr(self, "_locally_aborted", False) and self._native is not None

    @exclusive
    def abort_local(self) -> None:
        """Release this rank's Global Clos Buffer without rendezvous with the old peers.

        The recovery framework must first join host calls and guarantee that neither
        local kernels nor remote transfers can access the old heap. Call outside graph
        capture, in the original device context. Construct a new Buffer collectively on
        the recovered process group. Never reuse handles or graphs from this Buffer.
        """
        from .buffer import _is_capturing

        if _is_capturing():
            raise RuntimeError("abort_local requires a call outside NPU graph capture")
        with _BOOTSTRAP_LOCK:
            if self._destroyed and not self._local_abort_incomplete():
                return
            try:
                self._native.abort_local()
            except Exception:
                # Preflight errors leave the Buffer usable. Once SHMEM started
                # teardown, suppress ordinary destruction, including Python GC.
                if self._native.local_abort_started():
                    self._destroyed = self._locally_aborted = True
                    # Preserve the native failure if trace cleanup also fails.
                    with suppress(Exception):
                        self._detach_trace(synchronized=True)
                raise
            self._destroyed = self._locally_aborted = True
            self._release_local_references()
            self._native = None
            self._communication_stream = None
            # The caller has already drained this Buffer before local teardown.
            self._detach_trace(synchronized=True)

    @exclusive
    def reinitialize(self):
        """Collectively destroy this Buffer and return a new one with the same arguments.

        All peers must participate, with no active calls, captured graphs or
        users of old SHMEM-backed outputs. The caller must stop submissions and
        join all host calls first: operations do not take the lifecycle lock.
        Device work must still complete normally. This does not support
        a dead peer, membership changes, or recovery after forcibly stopping
        device kernels. A device stop can leave SHMEM barrier generations and
        signals inconsistent; another barrier does not repair that state.
        Old handles belong to the old object.
        A teardown failure propagates without attempting construction.
        """
        from .buffer import _is_capturing

        if _is_capturing():
            raise RuntimeError("reinitialize Buffer outside NPU graph capture")
        if getattr(self, "_locally_aborted", False):
            raise RuntimeError("After local abort, construct a new Buffer on the recovered group")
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
