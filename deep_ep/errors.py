"""Public exceptions that do not require loading Torch or native libraries."""


class NotifyWaitAborted(RuntimeError):
    """The caller cancelled a Buffer's host-side notify count wait."""
