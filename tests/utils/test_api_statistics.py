"""CPU-only public-behavior tests for API statistics."""

from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from deep_ep.utils import api_statistics as api_statistics_module
from deep_ep.utils.api_statistics import ApiStatistics


@pytest.fixture
def statistics_factory(tmp_path, monkeypatch):
    created = []

    monkeypatch.setitem(
        sys.modules,
        "fcntl",
        SimpleNamespace(LOCK_EX=1, LOCK_UN=2, flock=lambda *args: None),
    )

    def create(*, log_path=None, interval="3600", enabled="true", console="false"):
        directory = Path(log_path) if log_path is not None else tmp_path / "log"
        monkeypatch.setenv("DEEPEP_API_STATISTICS_PATH", str(directory))
        monkeypatch.setenv("DEEPEP_API_STATISTICS_ENABLE", enabled)
        monkeypatch.setenv("DEEPEP_API_STATISTICS_INTERVAL", interval)
        monkeypatch.setenv("DEEPEP_API_STATISTICS_CONSOLE_OUTPUT", console)
        statistics = ApiStatistics()
        created.append(statistics)
        return statistics

    yield create
    for statistics in created:
        statistics.stop()


def read_rows(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        assert set(entry) == {"timestamp", "api_name", "count", "avg_ns"}
        assert "T" in entry["timestamp"]
        datetime.fromisoformat(entry["timestamp"])
        rows.append((entry["api_name"], entry["count"], entry["avg_ns"]))
    return rows


def test_log_aggregates_count_and_average(statistics_factory):
    statistics = statistics_factory()
    statistics.record("intranode_dispatch", 10)
    statistics.record("intranode_dispatch", 30)
    statistics.record("intranode_combine", 20)

    statistics.stop()

    assert read_rows(statistics.log_path / "buffer.json") == [
        ("intranode_dispatch", 2, 20),
        ("intranode_combine", 1, 20),
    ]


def test_stop_flushes_once_and_accepts_repeated_calls(statistics_factory):
    statistics = statistics_factory()
    statistics.record("get_dispatch_layout", 5)

    statistics.stop()
    statistics.stop()

    assert read_rows(statistics.log_path / "buffer.json") == [
        ("get_dispatch_layout", 1, 5)
    ]


def test_periodic_flush_only_writes_called_apis(statistics_factory):
    statistics = statistics_factory(interval="1")
    statistics.record("low_latency_dispatch", 17)
    log_path = statistics.log_path / "buffer.json"

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not log_path.exists():
        time.sleep(0.02)

    assert read_rows(log_path) == [("low_latency_dispatch", 1, 17)]


def test_multiple_cache_batches_flush_as_one_interval(statistics_factory):
    statistics = statistics_factory(interval="3")
    log_path = statistics.log_path / "buffer.json"

    statistics.record("intranode_dispatch", 10)
    statistics.record("intranode_dispatch", 30)
    time.sleep(1.2)
    assert not log_path.exists()

    statistics.record("intranode_dispatch", 20)
    statistics.stop()

    assert read_rows(log_path) == [("intranode_dispatch", 3, 20)]


def test_multithreaded_records_are_not_lost(statistics_factory):
    statistics = statistics_factory()
    barrier = threading.Barrier(8)

    def produce():
        barrier.wait()
        for _ in range(500):
            statistics.record("internode_dispatch", 7)

    threads = [threading.Thread(target=produce) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    statistics.stop()

    assert read_rows(statistics.log_path / "buffer.json") == [
        ("internode_dispatch", 4000, 7)
    ]


def test_missing_log_path_disables_statistics(monkeypatch):
    monkeypatch.delenv("DEEPEP_API_STATISTICS_PATH", raising=False)
    monkeypatch.setenv("DEEPEP_API_STATISTICS_ENABLE", "true")

    statistics = ApiStatistics()

    assert statistics.enabled is False
    assert statistics.log_path is None
    assert statistics._thread is None
    statistics.record("get_dispatch_layout", 1)
    statistics.stop()


def test_statistics_disabled_has_no_output(statistics_factory):
    statistics = statistics_factory(enabled="false")
    statistics.record("low_latency_combine", 10)
    statistics.stop()

    assert not statistics.log_path.exists()


def test_record_native_preserves_return_value_when_statistics_fails(tmp_path):
    code = """
import sys
import types
sys.modules['fcntl'] = types.SimpleNamespace(LOCK_EX=1, LOCK_UN=2, flock=lambda *args: None)
from deep_ep.utils import api_statistics as module
module.ApiStatistics.record = lambda *args: 1 / 0
module.initialize_api_statistics()
assert module.record_native('intranode_combine', lambda value: value + 1, 41) == 42
"""
    environment = dict(os.environ)
    environment["DEEPEP_API_STATISTICS_PATH"] = str(tmp_path / "log")
    environment["DEEPEP_API_STATISTICS_ENABLE"] = "true"
    subprocess.run([sys.executable, "-c", code], env=environment, check=True)


def test_record_native_preserves_business_exception(tmp_path):
    code = """
import sys
import types
sys.modules['fcntl'] = types.SimpleNamespace(LOCK_EX=1, LOCK_UN=2, flock=lambda *args: None)
from deep_ep.utils import api_statistics as module
module.initialize_api_statistics()

def fail():
    raise ValueError('business failure')

try:
    module.record_native('internode_combine', fail)
except ValueError as error:
    assert str(error) == 'business failure'
else:
    raise AssertionError('business exception was swallowed')
"""
    environment = dict(os.environ)
    environment["DEEPEP_API_STATISTICS_PATH"] = str(tmp_path / "log")
    environment["DEEPEP_API_STATISTICS_ENABLE"] = "true"
    subprocess.run([sys.executable, "-c", code], env=environment, check=True)


def test_machine_now_ignores_process_timezone(monkeypatch):
    machine_timezone = timezone(timedelta(hours=8))
    utc_now = datetime(2026, 12, 5, 11, 14, 37, tzinfo=timezone.utc)

    class FakeDateTime:
        @classmethod
        def now(cls, requested_timezone=None):
            if requested_timezone is None:
                return utc_now.replace(tzinfo=None)
            return utc_now.astimezone(requested_timezone)

    class FakeZoneInfo:
        @staticmethod
        def from_file(_stream):
            return machine_timezone

    monkeypatch.setattr(api_statistics_module, "datetime", FakeDateTime)
    monkeypatch.setattr(api_statistics_module, "ZoneInfo", FakeZoneInfo)
    monkeypatch.setattr(Path, "open", lambda *_args, **_kwargs: BytesIO())

    assert api_statistics_module._machine_now() == datetime(2026, 12, 5, 19, 14, 37)


def test_config_is_ndjson_with_one_entry_per_initialization(
    tmp_path, statistics_factory
):
    first = statistics_factory(log_path=tmp_path / "log")
    first.stop()
    second = statistics_factory(log_path=tmp_path / "log")
    second.stop()

    config = tmp_path / "deepep.config.json"
    lines = config.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines]

    assert all(list(json.loads(line)) == ["timestamp", "deepep_version"] for line in lines)
    assert len(entries) == 2
    assert all(set(entry) == {"deepep_version", "timestamp"} for entry in entries)
    assert all(isinstance(entry["deepep_version"], str) for entry in entries)
    for entry in entries:
        assert "T" in entry["timestamp"]
        datetime.fromisoformat(entry["timestamp"])
    assert config.with_suffix(".json.lock").exists()
    assert not config.with_suffix(".json.tmp").exists()


def test_config_write_failure_does_not_break_records(
    statistics_factory, monkeypatch
):
    def fail_config(_log_path):
        raise OSError("config unavailable")

    monkeypatch.setattr(api_statistics_module, "_write_config", fail_config)
    statistics = statistics_factory()
    statistics.record("get_dispatch_layout", 13)
    statistics.stop()

    assert read_rows(statistics.log_path / "buffer.json") == [
        ("get_dispatch_layout", 1, 13)
    ]


@pytest.mark.parametrize(
    ("writer", "argument", "name"),
    [
        (api_statistics_module._write_config, "log_path", "config"),
        (api_statistics_module._write_log, "path", "log"),
    ],
)
def test_write_lock_wait_has_timeout(tmp_path, monkeypatch, writer, argument, name):
    def blocked_flock(*_args):
        raise BlockingIOError

    monkeypatch.setitem(
        sys.modules,
        "fcntl",
        SimpleNamespace(
            LOCK_EX=1,
            LOCK_UN=2,
            LOCK_NB=4,
            flock=blocked_flock,
        ),
    )
    monkeypatch.setattr(
        api_statistics_module, "_LOCK_WRITE_TIMEOUT_SECONDS", 0.02
    )
    monkeypatch.setattr(api_statistics_module, "_LOCK_POLL_INTERVAL_SECONDS", 0.001)
    arguments = {argument: tmp_path / "log"}
    if name == "log":
        arguments["text"] = "line\n"
    else:
        arguments[argument] = tmp_path / "log"

    start = time.monotonic()
    with pytest.raises(TimeoutError, match=rf"{name} lock timed out"):
        writer(**arguments)
    assert time.monotonic() - start < 0.5


def test_config_write_does_not_block_initialization(statistics_factory, monkeypatch):
    config_started = threading.Event()
    release_config = threading.Event()

    def blocked_config(_log_path):
        config_started.set()
        release_config.wait(5)

    monkeypatch.setattr(api_statistics_module, "_write_config", blocked_config)

    start = time.monotonic()
    statistics = statistics_factory()
    assert time.monotonic() - start < 0.5
    assert config_started.wait(0.5)

    release_config.set()
    statistics.stop()


def test_pending_records_are_bounded_and_excess_is_discarded(
    statistics_factory, monkeypatch
):
    config_started = threading.Event()
    release_config = threading.Event()

    def blocked_config(_log_path):
        config_started.set()
        release_config.wait(5)

    monkeypatch.setattr(api_statistics_module, "_write_config", blocked_config)
    monkeypatch.setattr(api_statistics_module, "_MAX_PENDING_RECORDS", 3)
    statistics = statistics_factory()
    assert config_started.wait(0.5)

    for _ in range(100):
        statistics.record("intranode_dispatch", 7)
    assert len(statistics._pending) == 3

    release_config.set()
    statistics.stop()

    assert read_rows(statistics.log_path / "buffer.json") == [
        ("intranode_dispatch", 3, 7)
    ]


def test_blocked_log_write_bounds_queue_and_stop_wait(
    statistics_factory, monkeypatch
):
    writer_started = threading.Event()
    release_writer = threading.Event()
    original_write_log = api_statistics_module._write_log

    def blocked_write(path, text):
        writer_started.set()
        release_writer.wait(5)
        return original_write_log(path, text)

    monkeypatch.setattr(api_statistics_module, "_MAX_PENDING_RECORDS", 3)
    monkeypatch.setattr(api_statistics_module, "_write_log", blocked_write)
    monkeypatch.setattr(api_statistics_module, "_THREAD_JOIN_TIMEOUT_SECONDS", 0.05)
    statistics = statistics_factory(interval="1")
    statistics.record("intranode_dispatch", 7)
    assert writer_started.wait(2)

    for _ in range(100):
        statistics.record("intranode_dispatch", 7)
    assert len(statistics._pending) == 3

    start = time.monotonic()
    statistics.stop()
    assert time.monotonic() - start < 0.5

    release_writer.set()
    statistics._thread.join(2)
    assert read_rows(statistics.log_path / "buffer.json") == [
        ("intranode_dispatch", 1, 7),
        ("intranode_dispatch", 3, 7),
    ]


def test_final_write_waits_for_contended_lock(statistics_factory, monkeypatch):
    attempts = 0

    def contended_flock(_file_descriptor, operation):
        nonlocal attempts
        if operation & 4 and attempts == 0:
            attempts += 1
            raise BlockingIOError

    monkeypatch.setattr(api_statistics_module, "_write_config", lambda _path: None)
    monkeypatch.setitem(
        sys.modules,
        "fcntl",
        SimpleNamespace(
            LOCK_EX=1,
            LOCK_UN=2,
            LOCK_NB=4,
            flock=contended_flock,
        ),
    )
    monkeypatch.setattr(api_statistics_module, "_LOCK_POLL_INTERVAL_SECONDS", 0.001)
    statistics = statistics_factory()
    statistics.record("intranode_dispatch", 7)

    statistics.stop()

    assert attempts == 1
    assert read_rows(statistics.log_path / "buffer.json") == [
        ("intranode_dispatch", 1, 7)
    ]


def test_log_write_failure_disables_statistics(statistics_factory, monkeypatch):
    original_write_log = api_statistics_module._write_log
    attempts = 0

    def fail_once(path, text):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("temporary disk failure")
        return original_write_log(path, text)

    monkeypatch.setattr(api_statistics_module, "_write_log", fail_once)
    statistics = statistics_factory(interval="1")
    statistics.record("intranode_dispatch", 11)

    deadline = time.monotonic() + 2
    while attempts == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    statistics.stop()

    assert attempts == 1
    assert statistics.enabled is False
    assert not (statistics.log_path / "buffer.json").exists()


def test_warnings_as_errors_do_not_escape_statistics(tmp_path):
    code = """
import sys
import types
import warnings

warnings.simplefilter('error', RuntimeWarning)
sys.modules['fcntl'] = types.SimpleNamespace(LOCK_EX=1, LOCK_UN=2, LOCK_NB=4, flock=lambda *args: None)
from deep_ep.utils.api_statistics import ApiStatistics

statistics = ApiStatistics()
statistics.record('intranode_dispatch', 7)
statistics.stop()
assert statistics.enabled is False
"""
    environment = dict(os.environ)
    environment["DEEPEP_API_STATISTICS_PATH"] = str(tmp_path / "log")
    environment["DEEPEP_API_STATISTICS_ENABLE"] = "true"
    subprocess.run([sys.executable, "-W", "error", "-c", code], env=environment, check=True)


def test_statistics_does_not_spawn_writer_processes(tmp_path):
    script = tmp_path / "training.py"
    marker = tmp_path / "entrypoint.txt"
    script.write_text(
        """
import multiprocessing
import os
import sys
import types
from pathlib import Path

marker = Path(os.environ["ENTRY_MARKER"])
with marker.open("a", encoding="utf-8") as stream:
    stream.write("entry\\n")


def forbidden_get_context(*args, **kwargs):
    with marker.open("a", encoding="utf-8") as stream:
        stream.write("spawn\\n")
    raise AssertionError("writer process creation is forbidden")


multiprocessing.get_context = forbidden_get_context
sys.modules["fcntl"] = types.SimpleNamespace(
    LOCK_EX=1, LOCK_UN=2, flock=lambda *args: None
)
from deep_ep.utils import api_statistics as module

if hasattr(module, "os_name"):
    module.os_name = "posix"
statistics = module.ApiStatistics()
statistics.record("intranode_dispatch", 7)
statistics.stop()
assert marker.read_text(encoding="utf-8").splitlines() == ["entry"]
""",
        encoding="utf-8",
    )
    project_root = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["ENTRY_MARKER"] = str(marker)
    environment["DEEPEP_API_STATISTICS_PATH"] = str(tmp_path / "log")
    environment["DEEPEP_API_STATISTICS_ENABLE"] = "true"
    environment["PYTHONPATH"] = str(project_root)
    subprocess.run(
        [sys.executable, str(script)],
        cwd=project_root,
        env=environment,
        check=True,
    )


def test_stop_does_not_wait_indefinitely_for_writer(
    statistics_factory, monkeypatch
):
    writer_started = threading.Event()
    release_writer = threading.Event()

    def blocked_writer(_self):
        writer_started.set()
        release_writer.wait(5)

    monkeypatch.setattr(ApiStatistics, "_run", blocked_writer)
    monkeypatch.setattr(api_statistics_module, "_THREAD_JOIN_TIMEOUT_SECONDS", 0.05)
    statistics = statistics_factory()
    assert writer_started.wait(0.5)

    start = time.monotonic()
    statistics.stop()
    assert time.monotonic() - start < 0.5

    release_writer.set()
    if statistics._thread is not None:
        statistics._thread.join()


def test_rotation_keeps_five_numbered_backups(statistics_factory):
    initial = statistics_factory()
    log_path = initial.log_path
    initial.stop()
    log_path.mkdir(parents=True, exist_ok=True)
    buffer_log = log_path / "buffer.json"

    for _ in range(8):
        with buffer_log.open("ab") as stream:
            stream.truncate(100 * 1024 * 1024)
        statistics = statistics_factory(log_path=log_path)
        statistics.record("get_dispatch_layout", 1)
        statistics.stop()

    backups = sorted(log_path.glob("buffer_*.json"))
    assert len(backups) == 5
    assert buffer_log.exists()
    assert all(path.stat().st_size > 0 for path in backups)


def test_environment_invalid_values_fall_back(statistics_factory):
    statistics = statistics_factory(
        interval="invalid", enabled="invalid", console="invalid"
    )

    assert statistics.enabled is True
    assert statistics.console_output is False
    assert statistics.interval == 60
    statistics.stop()


def test_interval_is_at_least_one(statistics_factory):
    statistics = statistics_factory(interval="0")
    assert statistics.interval == 1
    statistics.stop()


def test_console_output(statistics_factory, capfd):
    statistics = statistics_factory(console="true")
    statistics.record("intranode_combine", 9)
    statistics.stop()

    entry = json.loads(capfd.readouterr().out)
    assert entry["api_name"] == "intranode_combine"
    assert entry["count"] == 1
    assert entry["avg_ns"] == 9
