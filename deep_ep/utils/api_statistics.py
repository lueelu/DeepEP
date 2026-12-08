"""Compatibility interfaces for legacy Buffer Python API statistics."""

from atexit import register
from collections import deque
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from json import dumps
from os import environ, replace, write
from pathlib import Path
from re import compile
from threading import Event, Lock, Thread
from time import monotonic, perf_counter_ns
from zoneinfo import ZoneInfo

_DEFAULT_LOG_ENABLE = True
_DEFAULT_LOG_CONSOLE_OUTPUT = False
_DEFAULT_LOG_INTERVAL = 60
_MAX_LOG_BYTES = 100 * 1024 * 1024
_MAX_LOG_BACKUPS = 5
_MAX_PENDING_RECORDS = 100_000
_LOCK_WRITE_TIMEOUT_SECONDS = 5.0
_LOCK_POLL_INTERVAL_SECONDS = 0.05
_THREAD_JOIN_TIMEOUT_SECONDS = 1.0
_LOG_BACKUP_PATTERN = compile(r"^buffer_(\d+)\.json$")


def _bool_env(name: str, default: bool) -> bool:
    value = environ.get(name)
    if value is None:
        return default
    return value == "true" if value in ("true", "false") else default


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(environ.get(name, str(default))))
    except ValueError:
        return default


def _path_env(name: str) -> Path | None:
    value = environ.get(name)
    return Path(value) if value else None


def _machine_now() -> datetime:
    try:
        with Path("/etc/localtime").open("rb") as stream:
            timezone = ZoneInfo.from_file(stream)
        return datetime.now(timezone).replace(tzinfo=None)
    except (FileNotFoundError, OSError, ValueError):
        return datetime.now()


def _acquire_write_lock(lock_stream, name: str, timeout: float) -> None:
    import fcntl

    deadline = monotonic() + timeout
    lock_flags = fcntl.LOCK_EX | getattr(fcntl, "LOCK_NB", 4)
    while True:
        try:
            fcntl.flock(lock_stream.fileno(), lock_flags)
            return
        except BlockingIOError:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Python API statistics {name} lock timed out"
                ) from None
            from time import sleep

            sleep(min(_LOCK_POLL_INTERVAL_SECONDS, remaining))


def _write_log(path: Path, text: str) -> None:
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as lock_stream:
        _acquire_write_lock(lock_stream, "log", _LOCK_WRITE_TIMEOUT_SECONDS)
        try:
            encoded = text.encode("utf-8")
            if path.name == "buffer.json" and path.exists():
                if path.stat().st_size + len(encoded) > _MAX_LOG_BYTES:
                    backups = []
                    for candidate in path.parent.iterdir():
                        match = _LOG_BACKUP_PATTERN.fullmatch(candidate.name)
                        if match:
                            backups.append((int(match.group(1)), candidate))
                    backups.sort()
                    if len(backups) >= _MAX_LOG_BACKUPS:
                        backups.pop(0)[1].unlink()
                    next_index = backups[-1][0] + 1 if backups else 0
                    replace(path, path.with_name(f"buffer_{next_index}.json"))
            with path.open("a", encoding="utf-8") as stream:
                stream.write(text)
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def _write_config(log_path: Path) -> None:
    import fcntl

    try:
        package_version = version("ascend-deepep")
    except PackageNotFoundError:
        package_version = "source"
    entry = {
        "timestamp": _machine_now().isoformat(timespec="milliseconds"),
        "deepep_version": package_version,
    }
    config = log_path.parent / "deepep.config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    lock_path = config.with_suffix(config.suffix + ".lock")
    with lock_path.open("a+b") as lock_stream:
        _acquire_write_lock(lock_stream, "config", 0.0)
        try:
            with config.open("a", encoding="utf-8") as stream:
                stream.write(dumps(entry) + "\n")
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def _write_console(text: str) -> None:
    for line in text.splitlines(keepends=True):
        encoded = line.encode("utf-8")
        write(1, encoded if encoded.endswith(b"\n") else encoded + b"\n")


class ApiStatistics:
    def __init__(self) -> None:
        self.log_path = _path_env("DEEPEP_API_STATISTICS_PATH")
        self.enabled = self.log_path is not None and _bool_env(
            "DEEPEP_API_STATISTICS_ENABLE", _DEFAULT_LOG_ENABLE
        )
        self.console_output = _bool_env(
            "DEEPEP_API_STATISTICS_CONSOLE_OUTPUT", _DEFAULT_LOG_CONSOLE_OUTPUT
        )
        self.interval = _int_env(
            "DEEPEP_API_STATISTICS_INTERVAL", _DEFAULT_LOG_INTERVAL
        )
        self._pending = deque(maxlen=_MAX_PENDING_RECORDS)
        self._cached_totals = {}
        self._stop = Event()
        self._thread = None
        if self.enabled:
            self._thread = Thread(target=self._run, daemon=True)
            self._thread.start()

    def record(self, api_name: str, duration_ns: int) -> None:
        if not self.enabled or len(self._pending) >= self._pending.maxlen:
            return
        self._pending.append((api_name, duration_ns))

    def _disable(self) -> None:
        self.enabled = False
        self._stop.set()

    def _run(self) -> None:
        try:
            _write_config(self.log_path)
        except Exception:
            pass

        ticks = 0
        try:
            while not self._stop.wait(1.0):
                self._drain_pending_to_cache()
                ticks += 1
                if ticks == self.interval:
                    if not self._drain_cache_to_file():
                        return
                    ticks = 0
            self._drain_pending_to_cache()
            self._drain_cache_to_file()
        except Exception:
            self._disable()

    def _drain_pending_to_cache(self) -> None:
        while True:
            try:
                api_name, duration_ns = self._pending.popleft()
            except IndexError:
                break
            count, total_ns = self._cached_totals.get(api_name, (0, 0))
            self._cached_totals[api_name] = (count + 1, total_ns + duration_ns)

    def _drain_cache_to_file(self) -> bool:
        if not self._cached_totals:
            return True
        timestamp = _machine_now().isoformat(timespec="milliseconds")
        text = "".join(
            dumps(
                {
                    "timestamp": timestamp,
                    "api_name": api_name,
                    "count": count,
                    "avg_ns": total_ns // count,
                }
            )
            + "\n"
            for api_name, (count, total_ns) in self._cached_totals.items()
        )
        try:
            _write_log(self.log_path / "buffer.json", text)
        except Exception:
            self._disable()
            return False
        self._cached_totals.clear()
        if self.console_output:
            _write_console(text)
        return True

    def stop(self) -> None:
        self._disable()
        if self._thread is None:
            return
        self._thread.join(_THREAD_JOIN_TIMEOUT_SECONDS)


_STATISTICS = None
_STATISTICS_LOCK = Lock()
_INITIALIZED = False


def initialize_api_statistics() -> None:
    global _INITIALIZED, _STATISTICS
    if _INITIALIZED:
        return
    with _STATISTICS_LOCK:
        if _INITIALIZED:
            return
        try:
            _STATISTICS = ApiStatistics()
            register(_STATISTICS.stop)
        except Exception:
            pass
        finally:
            _INITIALIZED = True


def record_native(api_name: str, function, *args, **kwargs):
    statistics = _STATISTICS
    start_ns = 0
    record_enabled = False
    if statistics is not None and statistics.enabled:
        try:
            start_ns = perf_counter_ns()
            record_enabled = True
        except Exception:
            pass
    result = function(*args, **kwargs)
    if record_enabled:
        try:
            statistics.record(api_name, perf_counter_ns() - start_ns)
        except Exception:
            pass
    return result
