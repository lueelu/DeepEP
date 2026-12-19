"""Python monitor lifecycle and native generation-reuse regression checks."""

import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]

TRACE_STARTUP_FAULTS = ("bad-log-dir", "thread-start", "bad-native-config")
NPU_TRACE_FAULTS = (
    "bad-log-dir",
    "thread-start",
    "close-sync",
    "log-write-error",
    "late-completion",
    "bad-native-config",
    "slot-reuse",
)


@pytest.fixture
def trace_module(monkeypatch):
    monkeypatch.setenv("DEEPEP_TRACE_RECORDER_ENABLE", "1")
    monkeypatch.setenv("DEEPEP_TRACE_DIR", "unused")
    module = load_trace_module()
    yield module
    module.KernelTrace.shutdown()


@pytest.fixture
def monitor(trace_module, tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPEP_TRACE_DIAGNOSTIC_MODE", "")
    monkeypatch.setenv("DEEPEP_TRACE_DIAGNOSTIC_TIMING", "0")
    trace_module.KernelTrace._benchmark_directory = tmp_path
    return trace_module.KernelTrace


class TraceSource:
    poll_interval_ms = 60_000
    kernel_trace_recorder_version = 1

    def __init__(self, identity=1):
        self.identity = identity

    def get_kernel_trace(self):
        return self

    def calibration(self):
        return {"event": "calibration", "device": self.identity - 1}

    def synchronize(self):
        pass

    def drain_production_batches(self, *args):
        return []


def test_python_monitor_shared_source_and_shutdown(tmp_path, monitor):
    polled = threading.Event()

    class Source(TraceSource):
        synchronized = False

        def __init__(self):
            super().__init__()
            self.queue = [{"event": "launch", "gid": 1}]
            self.closed = False

        def drain_trace_json(self, closing=False):
            if threading.current_thread().name == "deepep-kernel-trace":
                polled.set()
            result, self.queue = self.queue, []
            if closing:
                assert self.synchronized
                result.append({"event": "summary"})
                self.closed = True
            return "".join(json.dumps(row) + "\n" for row in result)

        def synchronize(self):
            self.synchronized = True

    source = Source()
    first = monitor.attach(source)
    worker = monitor._thread
    second = monitor.attach(source)
    assert first == second and monitor._thread is worker
    assert polled.wait(2)
    monitor.detach(first)
    assert not source.closed
    source.queue.append({"event": "end", "gid": 1})
    monitor.detach(second)
    assert source.closed
    files = list(tmp_path.glob("kernel-*.jsonl"))
    assert len(files) == 1
    rows = [json.loads(line) for line in files[0].read_text().splitlines()]
    assert [row["event"] for row in rows] == ["calibration", "launch", "end", "summary"]
    monitor.shutdown()
    assert not worker.is_alive()


def test_shutdown_skips_cleanup_while_poller_holds_lock(monkeypatch):
    module = load_trace_module()
    monitor = module.KernelTrace
    entered = threading.Event()
    release = threading.Event()
    sources = {1: object()}
    closed = []

    def block_while_holding_lock():
        with monitor._lock:
            entered.set()
            release.wait(timeout=5)

    def close_source(identity, entry):
        closed.append((identity, entry))
        del monitor._sources[identity]

    worker = threading.Thread(target=block_while_holding_lock, daemon=True)
    monkeypatch.setattr(module, "_TRACE_THREAD_JOIN_TIMEOUT_S", 0.01)
    monkeypatch.setattr(monitor, "_thread", worker)
    monkeypatch.setattr(monitor, "_sources", sources.copy())
    monkeypatch.setattr(monitor, "_close_source", close_source)
    worker.start()
    try:
        assert entered.wait(timeout=2)
        with pytest.warns(RuntimeWarning, match="polling thread shutdown timed out"):
            monitor.shutdown()
        assert monitor._stop.is_set()
        assert worker.is_alive()
        assert monitor._thread is worker
        assert monitor._sources == sources
        assert not closed
    finally:
        release.set()
        worker.join(timeout=2)

    assert not worker.is_alive()
    monitor.shutdown()
    assert closed == list(sources.items())
    assert not monitor._sources
    assert monitor._thread is None


@pytest.mark.parametrize("close_kind", ["last-group", "last-source", "shutdown"])
def test_production_close_keeps_batches_after_sync_error(tmp_path, monkeypatch, close_kind, trace_module):
    monitor = trace_module.KernelTrace
    events = []

    class Recorder:
        bus_id = 8

        def __init__(self):
            self.files = {}

        def attach(self, comm_id):
            self.files[comm_id] = (tmp_path / f"{comm_id}.jsonl").open("wb")

        def detach(self, comm_id):
            events.append(("detach", comm_id))
            self.files.pop(comm_id).close()

        def write(self, batches):
            for comm_id, payload in batches:
                events.append(("write", comm_id, payload))
                self.files[comm_id].write(payload)
                self.files[comm_id].flush()

    class Source(TraceSource):
        def __init__(self):
            super().__init__()
            self.pending = [("1", b'{"gid":1}\n')]

        def synchronize(self):
            events.append(("sync",))
            self.pending.append(("1", b'{"gid":3}\n'))
            raise RuntimeError("device synchronization timed out")

        def drain_production_batches(self, bus_id, closing=False):
            assert bus_id == recorder.bus_id
            events.append(("drain", closing))
            batches, self.pending = self.pending, []
            return batches

    recorder, source = Recorder(), Source()
    monkeypatch.setattr(trace_module._TraceRecorder, "open", lambda *args: recorder)
    closing_source = close_kind != "last-group"
    try:
        assert monitor.attach(source, "1") == source.identity
        if not closing_source:
            assert monitor.attach(source, "2") == source.identity
        with monitor._lock:
            monitor._drain(monitor._sources[source.identity])
            source.pending.append(("1", b'{"gid":2}\n'))

        with pytest.warns(RuntimeWarning, match="device synchronization timed out"):
            if close_kind == "shutdown":
                monitor.shutdown()
            else:
                monitor.detach(source.identity, "1")

        assert events == [
            ("drain", False),
            ("write", "1", b'{"gid":1}\n'),
            ("drain", False),
            ("write", "1", b'{"gid":2}\n'),
            ("sync",),
            ("drain", closing_source),
            ("write", "1", b'{"gid":3}\n'),
            ("detach", "1"),
        ]
        assert [json.loads(line)["gid"] for line in (tmp_path / "1.jsonl").read_text().splitlines()] == [1, 2, 3]
        if closing_source:
            assert source.identity not in monitor._sources
            assert not recorder.files
        else:
            assert monitor._sources[source.identity]["groups"] == {"2": 1}
            assert set(recorder.files) == {"2"}
    finally:
        for comm_id in tuple(recorder.files):
            monitor.detach(source.identity, comm_id, synchronized=True)
        monitor.shutdown()


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_poll_drains_other_sources_after_logging_failure(monitor):
    continued = threading.Event()

    class Source(TraceSource):
        def drain_trace_json(self, closing=False):
            if not closing:
                if self.identity == 1:
                    raise OSError("disk full")
                continued.set()
            return ""

    with monitor._lock:
        for identity in (1, 2):
            assert monitor.attach(Source(identity)) == identity
        worker = monitor._thread

    assert continued.wait(2), "logging failure stopped polling other sources"
    with monitor._lock:
        assert monitor._sources[1]["failed"]
        assert worker is monitor._thread and worker.is_alive()


class GroupRecorder:
    bus_id = 0

    def __init__(self):
        self.groups = set()

    def attach(self, comm_id):
        self.groups.add(comm_id)

    def detach(self, comm_id):
        self.groups.remove(comm_id)

    def write(self, batches):
        pass


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("reuse_source", [False, True], ids=["first-source", "shared-source"])
def test_production_attach_failure_stays_local_under_warning_filter(monkeypatch, reuse_source, trace_module):
    monitor = trace_module.KernelTrace
    source = TraceSource()

    class Recorder(GroupRecorder):
        @classmethod
        def open(cls, source, device, comm_id):
            if comm_id == "2":
                raise PermissionError("cannot open trace directory")
            return cls()

        def attach(self, comm_id):
            if comm_id == "2":
                raise PermissionError("cannot create trace group files")
            super().attach(comm_id)

    monkeypatch.setattr(trace_module, "_TraceRecorder", Recorder)
    if reuse_source:
        assert monitor.attach(source, "1") == 1
    assert monitor.attach(source, "2") is None
    assert monitor.attach(source, "3") == 1


def test_production_poll_thread_start_failure(monkeypatch, trace_module):
    monitor = trace_module.KernelTrace
    recorder = GroupRecorder()
    monkeypatch.setattr(trace_module._TraceRecorder, "open", lambda *args: recorder)
    source = TraceSource()
    start = threading.Thread.start

    def fail_poller_start(thread):
        if thread is monitor._thread:
            assert recorder.groups == {"1"}
            raise RuntimeError("can't start new thread")
        return start(thread)

    with monkeypatch.context() as fault:
        fault.setattr(threading.Thread, "start", fail_poller_start)
        with pytest.warns(RuntimeWarning, match="can't start new thread"):
            assert monitor.attach(source, "1") is None
    assert monitor._sources == {} and monitor._thread is None
    assert not recorder.groups

    assert monitor.attach(source, "1") == source.identity
    worker = monitor._thread
    assert worker.is_alive() and recorder.groups == {"1"}
    monitor.shutdown()
    assert not worker.is_alive() and not recorder.groups


def test_native_generation_reuse(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ required to execute native Host protocol test")
    acl = tmp_path / "acl"
    acl.mkdir()
    (acl / "acl.h").write_text("""
#pragma once
#include <cstdint>
#include <cstdlib>
using aclError=int;
using aclrtStream=void*;
using aclrtContext=void*;
constexpr int ACL_SUCCESS=0, ACL_HOST_REGISTER_MAPPED=1;
inline int mock_free_host_calls=0, mock_unregister_calls=0;
inline int mock_sync_calls=0, mock_timed_sync_calls=0, mock_sync_timeout_ms=0;
inline int mock_stream_sync_calls=0, mock_destroy_stream_calls=0;
inline bool mock_sync_fails=false;
inline bool mock_host_register_fails=false, mock_stream_sync_fails=false, mock_publish_tick=true;
inline int aclrtGetCurrentContext(void** p){*p=(void*)1;return 0;}
inline int aclrtSetCurrentContext(void*){return 0;}
inline int aclrtGetDevice(int* p){*p=0;return 0;}
inline int aclrtMallocHost(void** p,size_t n){*p=calloc(1,n);return !*p;}
inline int aclrtFreeHost(void* p){++mock_free_host_calls;free(p);return 0;}
inline int aclrtHostRegister(void* p,size_t,int,void** q)
{
    if (mock_host_register_fails) return 1;
    *q = p;
    return ACL_SUCCESS;
}
inline int aclrtHostUnregister(void*){++mock_unregister_calls;return 0;}
inline int aclrtCreateStream(void** p){*p=(void*)1;return 0;}
inline int aclrtDestroyStream(void*){++mock_destroy_stream_calls;return ACL_SUCCESS;}
inline int aclrtSynchronizeStream(void*)
{
    ++mock_stream_sync_calls;
    return mock_stream_sync_fails ? 1 : ACL_SUCCESS;
}
inline int aclrtSynchronizeDevice(){++mock_sync_calls;return 0;}
inline int aclrtSynchronizeDeviceWithTimeout(int32_t timeout_ms)
{
    ++mock_timed_sync_calls;
    mock_sync_timeout_ms = timeout_ms;
    return mock_sync_fails ? 1 : ACL_SUCCESS;
}
""")
    source = tmp_path / "test.cpp"
    source.write_text(
        r"""
#include "acl/acl.h"
#include "runtime/kernel_trace.h"
#include "common/kernel_trace_layout.h"
#include <cassert>
#include <chrono>
#include <thread>
#include <iostream>
#include <stdexcept>
using namespace ascend_deepep::trace;
extern "C" void kernel_trace_clock_do(void*,uint8_t* p)
{
    if (mock_publish_tick) *reinterpret_cast<uint64_t*>(p) = 100;
}
int main(){
    unsetenv("DEEPEP_TRACE_RECORDER_ENABLE");
    setenv("DEEPEP_TRACE_DIR", "/unused", 1);
    assert(!KernelTrace::Open());
    setenv("DEEPEP_TRACE_RECORDER_ENABLE", "1", 1);
    unsetenv("DEEPEP_TRACE_DIR");
    assert(!KernelTrace::Open());
    setenv("DEEPEP_TRACE_DIR", "", 1);
    assert(!KernelTrace::Open());
    setenv("DEEPEP_TRACE_DIR", "/unused", 1);
    unsetenv("DEEPEP_TRACE_POLL_INTERVAL_MS");
    unsetenv("DEEPEP_TRACE_TIMEOUT_MS");
    constexpr auto done_word = kTraceDoneSeqOffset / sizeof(uint64_t);
    constexpr auto begin_word = kTraceBeginSeqOffset / sizeof(uint64_t);
    const char* comm_id = "18446744073709551615";
    for (bool override_timeout : {false, true}) {
        if (override_timeout) setenv("DEEPEP_TRACE_TIMEOUT_MS", "10", 1);
        auto recorder_source = KernelTrace::Open();
        assert(recorder_source && recorder_source->PollIntervalMs() == 2);
        assert(!recorder_source->Reserve(0, 1, 2, "dispatch", "direct_dispatch_udma_kernel").address);
        auto root = std::make_shared<TraceMetadata>();
        root->labels["comm_id"] = comm_id;
        root->op_counters = std::make_shared<KernelOpCounters>();
        auto meta = MakeCallMetadata(root, 12, 13, 4);
        ScopedTraceMetadata scope(meta);
        auto ticket = recorder_source->Reserve(0, 1, 3, "dispatch", "direct_dispatch_udma_kernel");
        assert(ticket.address);
        auto* first = reinterpret_cast<uint64_t*>(ticket.address);
        auto* second = reinterpret_cast<uint64_t*>(ticket.address + kTraceCoreBytes);
        auto* third = reinterpret_cast<uint64_t*>(ticket.address + 2 * kTraceCoreBytes);
        first[0] = 25; first[begin_word] = ticket.sequence - 1;
        second[0] = 100; second[begin_word] = ticket.sequence;
        third[0] = 50; third[begin_word] = ticket.sequence;
        recorder_source->Submit(ticket, 1000, 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        auto pending = recorder_source->DrainProductionBatches(0);
        if (override_timeout) {
            assert(pending.size() == 1);
            std::cout << pending.at(comm_id);
        } else {
            assert(pending.empty());
        }
        assert(recorder_source->DrainProductionBatches(0).empty());
        first[1] = 300; first[done_word] = ticket.sequence;
        second[1] = 200; second[done_word] = ticket.sequence;
        third[1] = 250; third[done_word] = ticket.sequence - 1;
        assert(recorder_source->Drain(false, true).empty());
        third[done_word] = ticket.sequence;
        auto done = recorder_source->Drain(false, true);
        assert(done.size() == 1 && done[0].event == "end");
        assert(done[0].values.at("gid") == static_cast<int64_t>(ticket.sequence));
        assert(done[0].values.at("start_tick") == 25 && done[0].values.at("end_tick") == 300);
        if (!override_timeout) continue;

        const auto remaining_slots = recorder_source->Calibration().values.at("slots") - 1;
        assert(remaining_slots == 127);
        for (int i = 0; i < remaining_slots; ++i) {
            auto other = recorder_source->Reserve(0, 1, 1, "dispatch", "direct_dispatch_udma_kernel");
            assert(other.address);
            auto* words = reinterpret_cast<uint64_t*>(other.address);
            words[0] = 100; words[1] = 200; words[done_word] = other.sequence;
            recorder_source->Submit(other, 1000, 0);
        }
        assert(recorder_source->Drain(false, true).size() == static_cast<size_t>(remaining_slots));
        auto reused = recorder_source->Reserve(0, 1, 3, "notify_dispatch", "notify_dispatch_kernel");
        assert(reused.address == ticket.address && reused.sequence != ticket.sequence);
        recorder_source->Submit(reused, 1000, 0);
        auto ready = recorder_source->Reserve(0, 1, 1, "dispatch", "direct_dispatch_udma_kernel");
        assert(ready.address);
        auto* words = reinterpret_cast<uint64_t*>(ready.address);
        words[0] = 100; words[1] = 200; words[done_word] = ready.sequence;
        recorder_source->Submit(ready, 1000, 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        std::cout << recorder_source->DrainProductionBatches(0).at(comm_id);
        assert(recorder_source->DrainProductionBatches(0).empty());
        first[0] = 75; first[1] = 500; first[done_word] = reused.sequence;
        second[0] = 90; second[1] = 525; second[done_word] = reused.sequence;
        third[0] = 85; third[1] = 510; third[done_word] = reused.sequence;
        std::cout << recorder_source->DrainProductionBatches(0).at(comm_id);
    }
    {
        const char* kernels[] = {
            "notify_dispatch_kernel", "cached_notify_dispatch_kernel", "direct_dispatch_udma_kernel",
            "cached_notify_combine_kernel", "direct_combine_udma_comm_kernel",
            "direct_combine_udma_reduce_kernel", "direct_combine_udma_early_kernel",
            "direct_combine_udma_remaining_kernel", "direct_combine_udma_pipeline_kernel"
        };
        auto recorder_source = KernelTrace::Open();
        assert(recorder_source);
        auto root = std::make_shared<TraceMetadata>();
        root->labels["comm_id"] = comm_id;
        root->op_counters = std::make_shared<KernelOpCounters>();
        ScopedTraceMetadata scope(MakeCallMetadata(root, 12, 13, 4));
        for (int round = 0; round < 2; ++round) {
            for (auto* kernel : kernels) {
                const auto ticket = recorder_source->Reserve(0, 1, 1, "generic-op", kernel);
                assert(ticket.address);
                auto* words = reinterpret_cast<uint64_t*>(ticket.address);
                words[0] = 100; words[1] = 200; words[done_word] = ticket.sequence;
                recorder_source->Submit(ticket, 1000, 0);
            }
            std::cout << recorder_source->DrainProductionBatches(0).at(comm_id);
        }
    }
    setenv("DEEPEP_TRACE_POLL_INTERVAL_MS", "0", 1);
    assert(!KernelTrace::Open());
    setenv("DEEPEP_TRACE_POLL_INTERVAL_MS", "8", 1);
    setenv("DEEPEP_TRACE_TIMEOUT_MS", "1.5", 1);
    assert(!KernelTrace::Open());
    setenv("DEEPEP_TRACE_TIMEOUT_MS", "60000", 1);
    {
        auto recorder_source = KernelTrace::Open();
        assert(recorder_source && recorder_source->PollIntervalMs() == 8);
        setenv("DEEPEP_TRACE_TIMEOUT_MS", "1", 1);
        auto root = std::make_shared<TraceMetadata>();
        root->labels["comm_id"] = "18446744073709551615";
        root->op_counters = std::make_shared<KernelOpCounters>();
        ScopedTraceMetadata scope(root);
        auto ticket = recorder_source->Reserve(0, 1, 1, "dispatch", "direct_dispatch_udma_kernel");
        assert(ticket.address);
        recorder_source->Submit(ticket, 1000, 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        assert(recorder_source->Drain(false, true).empty());
        auto* ticks = reinterpret_cast<uint64_t*>(ticket.address);
        ticks[0] = 100; ticks[1] = 200; ticks[done_word] = ticket.sequence;
        auto done = recorder_source->Drain(false, true);
        assert(done.size() == 1 && done[0].event == "end");
    }
    unsetenv("DEEPEP_TRACE_POLL_INTERVAL_MS");
    unsetenv("DEEPEP_TRACE_TIMEOUT_MS");
    TraceMetadata outer;
    outer.values["api_call_id"] = 999;
    ExchangeTraceMetadata(std::make_shared<const TraceMetadata>(outer));
    std::thread other([] {
        assert(!CurrentTraceMetadata());
        TraceMetadata local; local.values["api_call_id"] = 123;
        ScopedTraceMetadata scope(std::make_shared<const TraceMetadata>(local));
        assert(CurrentTraceMetadata()->values.at("api_call_id") == 123);
    });
    other.join();
    assert(CurrentTraceMetadata()->values.at("api_call_id") == 999);
    for (bool cleanup_succeeds : {false, true}) {
        auto sink = KernelTrace::Open();
        assert(sink);
        const int timed_sync_calls = mock_timed_sync_calls;
        const int sync_calls = mock_sync_calls;
        const int free_calls = mock_free_host_calls;
        const int unregister_calls = mock_unregister_calls;
        mock_sync_fails = true;
        bool sync_failed = false;
        try { sink->Synchronize(); }
        catch (const std::runtime_error&) { sync_failed = true; }
        assert(sync_failed && mock_timed_sync_calls == timed_sync_calls + 1);
        assert(mock_sync_timeout_ms == 2000);

        mock_sync_fails = !cleanup_succeeds;
        sink.reset();
        assert(mock_timed_sync_calls == timed_sync_calls + 2 && mock_sync_calls == sync_calls);
        assert(mock_sync_timeout_ms == 2000);
        assert(mock_unregister_calls == unregister_calls + cleanup_succeeds);
        assert(mock_free_host_calls == free_calls + cleanup_succeeds);
    }
    {
        const int free_calls = mock_free_host_calls;
        const int unregister_calls = mock_unregister_calls;
        const int timed_sync_calls = mock_timed_sync_calls;
        const int stream_sync_calls = mock_stream_sync_calls;
        mock_host_register_fails = true;
        assert(!KernelTrace::Open());
        mock_host_register_fails = false;
        assert(mock_free_host_calls == free_calls + 1);
        assert(mock_unregister_calls == unregister_calls);
        assert(mock_timed_sync_calls == timed_sync_calls && mock_stream_sync_calls == stream_sync_calls);
    }
    for (bool stream_sync_fails : {true, false}) {
        const int free_calls = mock_free_host_calls;
        const int unregister_calls = mock_unregister_calls;
        const int timed_sync_calls = mock_timed_sync_calls;
        const int stream_sync_calls = mock_stream_sync_calls;
        const int destroy_stream_calls = mock_destroy_stream_calls;
        mock_stream_sync_fails = stream_sync_fails;
        mock_publish_tick = stream_sync_fails;
        assert(!KernelTrace::Open());
        assert(mock_stream_sync_calls == stream_sync_calls + 1);
        assert(mock_destroy_stream_calls == destroy_stream_calls + 1);
        assert(mock_timed_sync_calls == timed_sync_calls + 1);
        assert(mock_unregister_calls == unregister_calls + 1);
        assert(mock_free_host_calls == free_calls + 1);
    }
    mock_publish_tick = true;
    {
        const int free_calls = mock_free_host_calls;
        const int unregister_calls = mock_unregister_calls;
        auto sink = KernelTrace::Open();
        assert(sink && sink->Calibration().values.at("tick") == 100);
        sink.reset();
        assert(mock_unregister_calls == unregister_calls + 1);
        assert(mock_free_host_calls == free_calls + 1);
    }
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "test"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-pthread",
            "-DASCEND_DEEPEP_ARCH=3510",
            "-I",
            str(tmp_path),
            "-I",
            str(ROOT / "csrc/direct"),
            str(ROOT / "csrc/direct/runtime/kernel_trace.cpp"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    result = subprocess.run([str(binary)], check=True, timeout=20, capture_output=True, text=True)
    started, unconfirmed, completed, late_completion, *kernel_rows = map(json.loads, result.stdout.splitlines())
    assert (started["type"], started["op_name"], started["op_count"], started["dispatch_count"]) == (
        "BEGIN",
        "direct_dispatch_udma_kernel",
        0,
        4,
    )
    assert len(started) == 22 and started["start_tick"] == 50 and started["start_time"] is not None
    assert (unconfirmed["type"], unconfirmed["op_name"]) == ("LAUNCH", "notify_dispatch_kernel")
    assert len(unconfirmed) == 17 and unconfirmed["start_tick"] is None and unconfirmed["start_time"] is None
    for timeout in (started, unconfirmed):
        assert timeout["launch_time"] is not None
        assert all(timeout[key] is None for key in ("end_time", "end_tick", "elapsed_ns"))
    assert (completed["type"], completed["start_tick"], completed["end_tick"]) == ("END", 100, 200)
    assert (late_completion["type"], late_completion["gid"]) == ("END", unconfirmed["gid"])
    assert (late_completion["start_tick"], late_completion["end_tick"]) == (75, 525)
    assert len(kernel_rows) == 2 * len(TRACE_KERNELS)
    by_kernel = {}
    for row in kernel_rows:
        kernel = row["op_name"]
        assert row["type"] == "END" and "op" not in row
        assert len(row) == (17 if kernel in SHORT_TRACE_KERNELS else 22)
        by_kernel.setdefault(kernel, []).append(row["op_count"])
    assert by_kernel == {kernel: [0, 1] for kernel in TRACE_KERNELS}


class MetadataTensor:
    dtype = "torch.bfloat16"

    def __init__(self, rows, cols):
        self.shape = (rows, cols)

    def size(self, dim):
        return self.shape[dim]

    def element_size(self):
        return 2

    def cpu(self):
        raise AssertionError("metadata collection must not read the device")


class MetadataNative:
    kernel_trace_diagnostic_version = 4
    kernel_trace_recorder_version = 1
    kernel_trace_metadata_version = 2

    def __init__(self):
        self.context = threading.local()

    def make_trace_metadata(self, fields, parent=None, recorder=False):
        return dict(parent or {}, **fields)

    def push_trace_metadata(self, template, api, handle):
        previous = getattr(self.context, "fields", {})
        self.context.fields = dict(template, api_call_id=api, handle_id=handle)
        return previous

    def restore_trace_metadata(self, previous):
        self.context.fields = previous


def load_trace_module():
    installed = importlib.util.find_spec("deep_ep.utils.kernel_trace")
    spec = importlib.util.spec_from_file_location("trace_metadata_test", installed.origin)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_call_and_handle_metadata_scopes():
    module = load_trace_module()
    native = MetadataNative()
    session = module.KernelTraceSession(native, "comm-a", 4, 12)
    assert session.diagnostic_mode == "" and not session.diagnostic_timing
    routes = MetadataTensor(32, 8)
    x = MetadataTensor(32, 6144)
    handle = type("Handle", (), {})()
    with session.call("dispatch", x, routes, 128, capacity=64) as fresh:
        assert fresh["topk"] == 8 and fresh["global_rank"] == 12
        handle._trace_handle_id = fresh["handle_id"]
        snapshot = dict(native.context.fields)
        with pytest.raises(RuntimeError):
            with session.call("combine", MetadataTensor(90, 6144), routes, 128, handle, capacity=64) as combine:
                assert combine["api_call_id"] != fresh["api_call_id"]
                assert combine["handle_id"] == fresh["handle_id"]
                assert combine["num_tokens"] == 32 and combine["api_input_rows"] == 90
                assert combine["topk"] == 8  # No weights needed to preserve routing K.
                raise RuntimeError("launch failed")
        assert native.context.fields == snapshot
    assert native.context.fields == {}
    with session.call("dispatch", x, routes, 128, handle, cached=True) as cached:
        assert cached["handle_id"] == fresh["handle_id"] and cached["cached"] == 1
        assert cached["api_call_id"] != fresh["api_call_id"]
    with session.call("dispatch", x, routes, 128) as another:
        assert another["handle_id"] != fresh["handle_id"]
    assert snapshot["api_name"] == "dispatch"


def test_metadata_thread_isolation():
    module = load_trace_module()
    native = MetadataNative()
    session = module.KernelTraceSession(native, "comm", 4)
    barrier = threading.Barrier(2)
    results = []

    def run(rows):
        with session.call("dispatch", MetadataTensor(rows, 128), MetadataTensor(rows, 8), 128) as fields:
            barrier.wait(timeout=2)
            assert native.context.fields == fields
            results.append(dict(fields))
        assert native.context.fields == {}

    threads = [threading.Thread(target=run, args=(rows,)) for rows in (32, 64)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)
        assert not thread.is_alive()
    assert len(results) == 2
    assert results[0]["api_call_id"] != results[1]["api_call_id"]
    assert {row["num_tokens"] for row in results} == {32, 64}


@pytest.mark.parametrize(
    "enable,directory,expected",
    [
        (None, None, False),
        (None, "unused", False),
        ("0", "unused", False),
        ("1", None, False),
        ("1", "", False),
        ("1", "unused", True),
    ],
)
def test_recorder_requires_both_environment_variables(monkeypatch, enable, directory, expected):
    module = load_trace_module()
    for key, value in (("DEEPEP_TRACE_RECORDER_ENABLE", enable), ("DEEPEP_TRACE_DIR", directory)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    assert module._recorder_enabled() is expected


def test_trace_group_initialization(monkeypatch):
    module = load_trace_module()
    native = MetadataNative()
    monkeypatch.setenv("DEEPEP_TRACE_RECORDER_ENABLE", "1")
    monkeypatch.setenv("DEEPEP_TRACE_DIR", "unused")
    monkeypatch.setattr(module.KernelTrace, "attach", lambda native, comm_id: 456)
    monkeypatch.setattr(module, "_global_rank", lambda: 9)
    proposals = []
    bit_counts = []
    comm_id = str((1 << 64) - 1)

    def randbits(bits):
        bit_counts.append(bits)
        return (1 << 64) - 1

    monkeypatch.setattr(module.secrets, "randbits", randbits)

    def gather(group, comm, size, value):
        proposals.append(value)
        return [proposals[0], (True, None, "", False)]

    first = module.attach_trace_session(native, None, 0, 2, gather)[1]
    second = module.attach_trace_session(native, None, 1, 2, gather)[1]
    assert first.fields["comm_id"] == second.fields["comm_id"] == comm_id
    assert first.fields["buffer_id"] != second.fields["buffer_id"]
    assert proposals[0][1] == comm_id and proposals[1][1] is None
    assert bit_counts == [64]
    monkeypatch.delenv("DEEPEP_TRACE_RECORDER_ENABLE")
    with pytest.raises(ValueError, match="all EP ranks"):
        module.attach_trace_session(native, None, 1, 2, gather)
    assert module.attach_trace_session(native, None, 0, 2, lambda *args: [(False, None, "", False)] * 2) == (None, None)


PERF_OPS = ("fresh_dispatch", "cached_dispatch", "combine_unweighted", "combine_weighted")
DEFAULT_NPU_AIV = 32


def overhead_result(off, on):
    """Paired, process-level samples; inner windows are not independent trials."""
    import math

    if len(off) != len(on) or len(off) < 6:
        raise ValueError("at least six matched process pairs are required")
    if any(not math.isfinite(v) or v <= 0 for v in (*off, *on)):
        raise ValueError("timings must be finite and positive")
    ratios = [100 * (b / a - 1) for a, b in zip(off, on)]
    rng = random.Random(20260823)
    estimates = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(10000))
    low, high = estimates[249], estimates[9749]
    return dict(
        status="PASS" if high < 1 else "FAIL" if low >= 1 else "INCONCLUSIVE",
        paired_overhead_percent=ratios,
        median_percent=statistics.median(ratios),
        bootstrap_95_percent=[low, high],
    )


@pytest.mark.parametrize("on,status", [([99] * 6, "PASS"), ([103] * 6, "FAIL"), ([96, 104] * 3, "INCONCLUSIVE")])
def test_overhead_acceptance(on, status):
    assert overhead_result([100] * 6, on)["status"] == status


@pytest.mark.parametrize("off,on", [([100] * 5, [100] * 5), ([0] * 6, [100] * 6), ([100] * 6, [float("nan")] * 6)])
def test_overhead_rejects_invalid_samples(off, on):
    with pytest.raises(ValueError):
        overhead_result(off, on)


def multinode_result_directory(directory, node):
    return directory / ("node0" if node == 0 else f"peer_node{node}")


FRESH_NOTIFY_KERNEL = "notify_dispatch_kernel"
CACHED_NOTIFY_KERNEL = "cached_notify_dispatch_kernel"
DISPATCH_KERNEL = "direct_dispatch_udma_kernel"
COMBINE_NOTIFY_KERNEL = "cached_notify_combine_kernel"
COMM_COMBINE_KERNEL = "direct_combine_udma_comm_kernel"
REDUCE_COMBINE_KERNEL = "direct_combine_udma_reduce_kernel"
SHORT_TRACE_KERNELS = {FRESH_NOTIFY_KERNEL, CACHED_NOTIFY_KERNEL, COMBINE_NOTIFY_KERNEL, REDUCE_COMBINE_KERNEL}
TRACE_KERNELS = SHORT_TRACE_KERNELS | {
    DISPATCH_KERNEL,
    COMM_COMBINE_KERNEL,
    "direct_combine_udma_early_kernel",
    "direct_combine_udma_remaining_kernel",
    "direct_combine_udma_pipeline_kernel",
}


def iter_production_trace(path):
    with path.open(encoding="utf-8") as log:
        for number, line in enumerate(log, 1):
            try:
                record = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid production trace JSON") from error
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: invalid production trace schema")
            yield record


def encode_production_trace(records):
    return "".join(json.dumps(record) + "\n" for record in records)


@pytest.mark.skipif(os.open not in os.supports_dir_fd, reason="requires POSIX directory descriptors")
def test_production_ring_writes_json_lines_and_rotates(tmp_path, monkeypatch):
    module = load_trace_module()
    monkeypatch.setattr(module, "_TRACE_FILE_LIMIT", len(b'{"gid":11}\n{"gid":12}\n'))
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        ring = module._LogRing(directory, "1", 0, ".owner")
        try:
            paths = [tmp_path / f"kernel-trace-1-0-{index}.json" for index in range(8)]
            assert all(path.read_bytes() == b"" for path in paths)

            ring.append(directory, b'{"gid":11}\n{"gid":12}\n{"gid":13}\n')
            assert paths[0].read_bytes() == b'{"gid":11}\n{"gid":12}\n'
            assert paths[1].read_bytes() == b'{"gid":13}\n'
            assert paths[2].read_bytes() == b""

            payload = "".join(f'{{"gid":{gid}}}\n' for gid in range(14, 28)).encode()
            ring.append(directory, payload)
            assert list(iter_production_trace(paths[0])) == [{"gid": 27}]
            assert all(path.stat().st_size <= module._TRACE_FILE_LIMIT for path in paths)
        finally:
            ring.close()
    finally:
        os.close(directory)


@pytest.mark.skipif(os.open not in os.supports_dir_fd, reason="requires POSIX directory descriptors")
@pytest.mark.parametrize("rotate", [False, True], ids=["append", "rotation"])
def test_production_ring_keeps_complete_records_when_a_write_fails(tmp_path, monkeypatch, rotate):
    import errno

    module = load_trace_module()
    monkeypatch.setattr(module, "_TRACE_WRITE_RETRY_DELAY_S", 0)
    if rotate:
        monkeypatch.setattr(module, "_TRACE_FILE_COUNT", 2)
        monkeypatch.setattr(module, "_TRACE_FILE_LIMIT", len(b'{"gid":1}\n{"gid":2}\n'))
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        ring = module._LogRing(directory, "1", 0, ".owner")
        try:
            ring.append(directory, b'{"gid":1}\n')
            if rotate:
                ring.append(directory, b'{"gid":2}\n{"gid":3}\n{"gid":4}\n')
                assert ring.index == 1
            real_write = os.write
            partial_write = False

            def fail_during_batch(fd, data):
                nonlocal partial_write
                if fd != ring.active:
                    return real_write(fd, data)
                if not partial_write:
                    partial_write = True
                    return real_write(fd, data[: len(b'{"gid":5}\n') + 2])
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

            with monkeypatch.context() as fault:
                fault.setattr(os, "write", fail_during_batch)
                with pytest.raises(OSError) as error:
                    ring.append(directory, b'{"gid":5}\n{"gid":6}\n')
            assert partial_write and error.value.errno == errno.ENOSPC
            active = tmp_path / "kernel-trace-1-0-0.json"
            assert active.read_bytes() == (b'{"gid":5}\n' if rotate else b'{"gid":1}\n{"gid":5}\n')
            assert ring.index == 0 and ring.size == active.stat().st_size
            if rotate:
                assert list(iter_production_trace(tmp_path / "kernel-trace-1-0-1.json")) == [{"gid": 3}, {"gid": 4}]
        finally:
            ring.close()
    finally:
        os.close(directory)


@pytest.mark.skipif(os.open not in os.supports_dir_fd, reason="requires POSIX directory descriptors")
def test_production_ring_preserves_rotation_target_if_truncate_fails(tmp_path, monkeypatch):
    import errno

    module = load_trace_module()
    monkeypatch.setattr(module, "_TRACE_FILE_COUNT", 2)
    monkeypatch.setattr(module, "_TRACE_FILE_LIMIT", len(b'{"gid":1}\n{"gid":2}\n{"gid":3}\n'))
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        ring = module._LogRing(directory, "1", 0, ".owner")
        try:
            ring.append(directory, b'{"gid":1}\n{"gid":2}\n{"gid":3}\n')
            for gid in range(4, 7):
                ring.append(directory, f'{{"gid":{gid}}}\n'.encode())

            def fail(*args, **kwargs):
                raise OSError(errno.EIO, "injected truncate failure")

            with monkeypatch.context() as fault:
                fault.setattr(os, "ftruncate", fail)
                with pytest.raises(OSError, match="injected truncate failure"):
                    ring.append(directory, b'{"gid":7}\n')
            assert list(iter_production_trace(tmp_path / "kernel-trace-1-0-0.json")) == [
                dict(gid=gid) for gid in range(1, 4)
            ]
            assert list(iter_production_trace(tmp_path / "kernel-trace-1-0-1.json")) == [
                dict(gid=gid) for gid in range(4, 7)
            ]
            assert ring.index == 1
        finally:
            ring.close()
    finally:
        os.close(directory)


@pytest.mark.skipif(os.open not in os.supports_dir_fd, reason="requires POSIX directory descriptors")
def test_recorder_reopen_preserves_same_process_history(tmp_path, monkeypatch):
    module = load_trace_module()
    device_uuid = "1" * 32
    first = module._TraceRecorder(0, device_uuid, tmp_path)
    try:
        first.attach("1")
        first.write([("1", b'{"gid":1}\n')])
        first.detach("1")
        assert first.directory is None
    finally:
        first.close()

    second = module._TraceRecorder(0, device_uuid, tmp_path)
    try:
        second.attach("2")
        second.write([("2", b'{"gid":2}\n')])
        second.detach("2")
        assert list(iter_production_trace(tmp_path / "kernel-trace-1-0-0.json")) == [{"gid": 1}]
        assert list(iter_production_trace(tmp_path / "kernel-trace-2-0-0.json")) == [{"gid": 2}]
    finally:
        second.close()

    # An interrupted older array writer can leave a stage hardlink to the ring file.
    stale_stage = tmp_path / (first.owner_prefix + "1.write-0")
    os.link(tmp_path / "kernel-trace-1-0-0.json", stale_stage)
    # A later job removes the abandoned stage and applies normal history cleanup.
    monkeypatch.setattr(module.os, "getpid", lambda: first.owner + 1)
    third = module._TraceRecorder(0, device_uuid, tmp_path)
    try:
        assert not list(tmp_path.glob("kernel-trace-*.json"))
        assert not stale_stage.exists()
    finally:
        third.close()


def validate_production_trace(directory, manifests, args):
    """Validate file ownership, schema, timing, and per-rank completeness of production trace logs."""
    from collections import defaultdict
    from datetime import datetime, timedelta
    import re

    api_version = getattr(args, "api_version", "v2")
    nnodes = getattr(args, "nnodes", 1)
    if not 1 <= nnodes <= args.ep_size or args.ep_size % nnodes:
        raise ValueError("invalid production trace node count")
    ranks_per_node = args.ep_size // nnodes
    trace_dirs = (
        [directory]
        if nnodes == 1
        else [multinode_result_directory(directory, node) / "trace" for node in range(nnodes)]
    )
    ranks = set(range(args.ep_size))
    if len(manifests) != args.ep_size or {m.get("rank") for m in manifests} != ranks:
        raise ValueError("invalid production trace manifest ranks")
    comm_text = manifests[0].get("trace_comm_id")
    if (
        not isinstance(comm_text, str)
        or not re.fullmatch(r"0|[1-9][0-9]{0,19}", comm_text)
        or int(comm_text) >= 1 << 64
    ):
        raise ValueError("invalid production trace communication ID")
    comm_id = int(comm_text)
    by_rank = {m["rank"]: m for m in manifests}
    for manifest in manifests:
        if (
            manifest.get("trace_comm_id") != comm_text
            or manifest.get("api_version", "v2") != api_version
            or manifest.get("precision_passed") is not True
            or manifest.get("trace_mode") != "production"
            or manifest.get("trace_ring_active") is not True
            or manifest.get("trace_slots") != 128
            or type(manifest.get("pid")) is not int
            or manifest["pid"] <= 0
        ):
            raise ValueError(f"rank {manifest['rank']}: invalid production trace manifest")

    file_pattern = re.compile(rf"kernel-trace-{comm_id}-(0|[1-9][0-9]*)-([0-7])\.json")
    files = {}
    for node, trace_dir in enumerate(trace_dirs):
        node_files = {}
        for path in trace_dir.glob("kernel-trace-*.json"):
            match = file_pattern.fullmatch(path.name)
            if not match or not path.is_file() or path.is_symlink() or path.stat().st_size > 1_000_000_000:
                raise ValueError(f"invalid production trace file: {path}")
            bus_id, index = map(int, match.groups())
            if bus_id >= 1 << 31:
                raise ValueError(f"invalid production trace bus ID: {path}")
            node_files.setdefault(bus_id, {})[index] = path
        if len(node_files) != ranks_per_node or any(set(ring) != set(range(8)) for ring in node_files.values()):
            raise ValueError(f"{trace_dir}: production trace must contain eight files per rank")
        files.update(((node, bus_id), ring) for bus_id, ring in node_files.items())

    wall_time_format = "%Y-%m-%d %H:%M:%S.%f"
    wall_time_pattern = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}")

    def wall_time(value, location):
        if isinstance(value, str) and wall_time_pattern.fullmatch(value):
            try:
                return datetime.strptime(value, wall_time_format)
            except ValueError:
                pass
        raise ValueError(f"{location}: invalid production trace wall time")

    microsecond = timedelta(microseconds=1)
    local_epoch = datetime(1970, 1, 1, 8)
    end_fields = {"end_time", "elapsed_ns", "end_tick"}
    device_fields = {"start_time", "start_tick"} | end_fields
    metadata_fields = {
        "gid",
        "op_name",
        "op_count",
        "dispatch_count",
        "bus_id",
        "rank",
        "num_sms",
        "pid",
        "stream",
        "comm_id",
        "launch_time",
    }
    common_fields = metadata_fields | device_fields | {"type"}
    expected_shape = dict(
        ep_size=args.ep_size,
        hidden_size=args.hidden,
        num_experts=args.ep_size * args.experts_per_rank,
        num_tokens=args.num_tokens,
        topk=args.num_topk,
    )
    effective_aiv = args.aiv or DEFAULT_NPU_AIV
    combine_aiv = args.combine_aiv or effective_aiv
    reduce_aiv = args.reduce_aiv or effective_aiv
    by_bus = {}
    bus_by_rank = {}
    seen = {}
    clock_offsets = {}
    completed = {rank: defaultdict(list) for rank in ranks}
    for (node, bus_id), ring in files.items():
        rank_start = node * ranks_per_node
        device = (node, bus_id)
        for index in range(8):
            path = ring[index]
            for number, row in enumerate(iter_production_trace(path), 1):
                location = f"{path}:{number}"
                op, kind = row.get("op_name"), row.get("type")
                if not isinstance(op, str) or op not in TRACE_KERNELS or kind not in ("BEGIN", "END", "LAUNCH"):
                    raise ValueError(f"{location}: invalid production trace op or type")
                shape_fields = expected_shape.keys() if op not in SHORT_TRACE_KERNELS else set()
                if set(row) != common_fields | shape_fields:
                    raise ValueError(f"{location}: invalid production trace schema for op {op}")
                if any(type(row[key]) is not int or row[key] != expected_shape[key] for key in shape_fields):
                    raise ValueError(f"{location}: invalid production trace shape metadata")

                limits = {
                    "gid": (1, (1 << 63) - 1),
                    "rank": (rank_start, rank_start + ranks_per_node - 1),
                    "comm_id": (comm_id, comm_id),
                    "bus_id": (bus_id, bus_id),
                    "pid": (1, (1 << 63) - 1),
                    "num_sms": (1, 64),
                    "stream": (0, (1 << 64) - 1),
                    "op_count": (0, (1 << 63) - 1),
                    "dispatch_count": (0, (1 << 63) - 1),
                }
                for key, (low, high) in limits.items():
                    if type(row[key]) is not int or not low <= row[key] <= high:
                        raise ValueError(f"{location}: invalid production trace {key}")
                expected_aiv = {
                    FRESH_NOTIFY_KERNEL: args.notify_aiv or effective_aiv,
                    COMM_COMBINE_KERNEL: combine_aiv,
                    COMBINE_NOTIFY_KERNEL: combine_aiv,
                    REDUCE_COMBINE_KERNEL: reduce_aiv,
                }.get(op, effective_aiv)
                if row["num_sms"] != expected_aiv:
                    raise ValueError(f"{location}: op {op} num_sms={row['num_sms']}, expected {expected_aiv}")
                rank, gid = row["rank"], row["gid"]
                if row["pid"] != by_rank[rank]["pid"]:
                    raise ValueError(f"{location}: production trace identity mismatch")
                if by_bus.setdefault(device, rank) != rank or bus_by_rank.setdefault(rank, device) != device:
                    raise ValueError(f"{location}: production trace bus/rank mismatch")
                wall_time(row["launch_time"], location)
                if kind == "LAUNCH":
                    if any(row[key] is not None for key in device_fields):
                        raise ValueError(f"{location}: production trace launch timeout has device timing")
                else:
                    start = row["start_tick"]
                    if type(start) is not int or start < 0:
                        raise ValueError(f"{location}: invalid production trace device ticks")
                    start_wall = wall_time(row["start_time"], location)
                    start_offset = ((start_wall - local_epoch) // microsecond) * 1000 - start
                    low, high = start_offset, start_offset + 999
                    if kind == "BEGIN":
                        if any(row[key] is not None for key in end_fields):
                            raise ValueError(f"{location}: production trace begin timeout has end timing")
                    else:
                        end, elapsed = row["end_tick"], row["elapsed_ns"]
                        if type(end) is not int or type(elapsed) is not int or end < start or elapsed != end - start:
                            raise ValueError(f"{location}: invalid production trace device ticks")
                        end_wall = wall_time(row["end_time"], location)
                        wall_elapsed = (end_wall - start_wall) // microsecond
                        if wall_elapsed not in {elapsed // 1000, (elapsed + 999) // 1000}:
                            raise ValueError(f"{location}: inconsistent production trace device wall time")
                        end_offset = ((end_wall - local_epoch) // microsecond) * 1000 - end
                        low, high = max(low, end_offset), min(high, end_offset + 999)
                        completed[rank][op].append((row["op_count"], row["dispatch_count"]))
                    if rank in clock_offsets:
                        previous_low, previous_high = clock_offsets[rank]
                        low, high = max(low, previous_low), min(high, previous_high)
                    if low > high:
                        raise ValueError(
                            f"{location}: inconsistent production trace calibration offset for rank {rank}"
                        )
                    clock_offsets[rank] = (low, high)

                metadata = {key: row[key] for key in metadata_fields | shape_fields}
                first, kinds = seen.setdefault((rank, gid), (metadata, set()))
                if first != metadata or kind in kinds or (kind != "END" and kinds & {"BEGIN", "LAUNCH"}):
                    raise ValueError(f"{location}: mismatched or duplicate production trace record")
                kinds.add(kind)

    if any("END" not in kinds for _, kinds in seen.values()):
        raise ValueError("production trace timeout without completion")
    per_kind = 1 + args.warmup + args.windows * args.iterations
    dispatch_ids = {
        FRESH_NOTIFY_KERNEL: [0, *range(2, per_kind + 1)],
        CACHED_NOTIFY_KERNEL: [1, *range(per_kind + 1, 2 * per_kind)],
        DISPATCH_KERNEL: list(range(2 * per_kind)),
    }
    combine_ops = (COMM_COMBINE_KERNEL, REDUCE_COMBINE_KERNEL)
    dispatch_ids.update({op: [0] * (2 * per_kind) for op in combine_ops})
    expected = {op: len(ids) for op, ids in dispatch_ids.items()}
    for rank, operations in completed.items():
        counts = {op: len(records) for op, records in operations.items()}
        if counts != expected:
            raise ValueError(f"rank {rank}: production trace completion counts {counts}, expected {expected}")
        for op, records in operations.items():
            for ordinal, (op_count, dispatch_count) in enumerate(sorted(records)):
                if op_count != ordinal:
                    raise ValueError(f"rank {rank} op {op}: op_count={op_count}, expected {ordinal}")
                expected_dispatch_count = dispatch_ids[op][ordinal]
                if dispatch_count != expected_dispatch_count:
                    raise ValueError(
                        f"rank {rank} op {op} op_count={ordinal}: dispatch_count={dispatch_count}, "
                        f"expected {expected_dispatch_count}"
                    )

    summary = re.compile(r"DeepEP trace recorder device [0-9]+: incomplete=([0-9]+) dropped=([0-9]+)")
    for trace_dir in trace_dirs:
        log_path = trace_dir.parent / "run.log"
        with log_path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                match = summary.search(line)
                if (match and any(int(value) for value in match.groups())) or any(
                    message in line
                    for message in (
                        "KernelTrace logging unavailable:",
                        "KernelTrace logging failed:",
                        "DeepEP trace recorder unavailable:",
                        "DeepEP kernel trace disabled:",
                    )
                ):
                    raise ValueError(f"{log_path}: production trace logger reported failure: {line.strip()}")


def assert_npu_trace_slot_reuse(trace, ep_size):
    completed_gids = [set() for _ in range(ep_size)]
    for path in trace.rglob("kernel-trace-*.json"):
        for row in iter_production_trace(path):
            if row["type"] == "END":
                completed_gids[row["rank"]].add(row["gid"])
    for rank, gids in enumerate(completed_gids):
        if len(gids) <= 128:
            raise AssertionError(f"rank {rank}: slot reuse needs more than 128 completed gids, got {len(gids)}")


@pytest.mark.parametrize("api_version", ["v1", "v2"])
def test_validate_production_trace(tmp_path, api_version):
    from types import SimpleNamespace

    args = SimpleNamespace(
        api_version=api_version,
        ep_size=1,
        num_tokens=128,
        hidden=6144,
        num_topk=8,
        experts_per_rank=32,
        warmup=0,
        windows=1,
        iterations=1,
        aiv=32,
        notify_aiv=16,
        combine_aiv=8,
        reduce_aiv=64,
    )
    comm_id = (1 << 64) - 1
    manifest = dict(
        rank=0,
        pid=100,
        api_version=api_version,
        precision_passed=True,
        trace_mode="production",
        trace_ring_active=True,
        trace_slots=128,
        trace_comm_id=str(comm_id),
    )
    trace = tmp_path / "trace"
    trace.mkdir()
    (tmp_path / "run.log").touch()
    files = [trace / f"kernel-trace-{comm_id}-4-{i}.json" for i in range(8)]
    for path in files:
        path.touch()

    rows = []

    def record(op, count, dispatch):
        row = dict(
            type="END",
            gid=len(rows) + 1,
            op_name=op,
            op_count=count,
            dispatch_count=dispatch,
            bus_id=4,
            rank=0,
            pid=100,
            stream=1 << 63,
            comm_id=comm_id,
            num_sms={FRESH_NOTIFY_KERNEL: 16, COMM_COMBINE_KERNEL: 8, REDUCE_COMBINE_KERNEL: 64}.get(op, 32),
            launch_time="2026-11-12 15:29:04.967346",
            start_time="2026-11-12 15:29:04.967558",
            end_time="2026-11-12 15:29:04.967564",
            start_tick=120000,
            end_tick=126000,
            elapsed_ns=6000,
        )
        if op not in SHORT_TRACE_KERNELS:
            row.update(ep_size=1, hidden_size=6144, num_experts=32, num_tokens=128, topk=8)
        rows.append(row)

    # Precision and one timed iteration each run fresh and cached Dispatch.
    for dispatch, notify in enumerate([FRESH_NOTIFY_KERNEL, CACHED_NOTIFY_KERNEL] * 2):
        record(notify, dispatch // 2, dispatch)
        record(DISPATCH_KERNEL, dispatch, dispatch)
    combine_ops = (COMM_COMBINE_KERNEL, REDUCE_COMBINE_KERNEL)
    for count in range(4):
        for op in combine_ops:
            record(op, count, 0)

    begin = dict(rows[0], type="BEGIN", end_time=None, elapsed_ns=None, end_tick=None)
    launch = dict(
        rows[2], type="LAUNCH", start_time=None, start_tick=None, end_time=None, end_tick=None, elapsed_ns=None
    )
    files[7].write_text(encode_production_trace([begin, launch]), encoding="utf-8")
    files[0].write_text(encode_production_trace(reversed(rows)), encoding="utf-8")
    validate_production_trace(trace, [manifest], args)

    def reject(records, message):
        files[0].write_text(encode_production_trace(records), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            validate_production_trace(trace, [manifest], args)

    reject(rows[1:], "without completion")
    reject(rows[:-1], "completion counts")
    reject(rows + [rows[0]], "duplicate production trace record")
    reject([dict(rows[0], num_sms=32), *rows[1:]], "expected 16")
    reject([*rows[:2], dict(rows[2], num_sms=16), *rows[3:]], "expected 32")
    reject([dict(rows[0], type=2), *rows[1:]], "invalid production trace op or type")
    reject([dict(rows[0], stream=0), *rows[1:]], "mismatched")
    reject([rows[0], dict(rows[1], dispatch_count=1), *rows[2:]], "dispatch_count")
    reject([rows[0], dict(rows[1], op_count=5), *rows[2:]], "op_count")
    for index, field in [(0, "num_sms"), (1, "topk")]:
        malformed = rows[index].copy()
        del malformed[field]
        reject([*rows[:index], malformed, *rows[index + 1 :]], "schema")
    files[0].write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid production trace JSON"):
        validate_production_trace(trace, [manifest], args)


@pytest.mark.parametrize("target", [1, 2], ids=["current-source", "next-source"])
def test_production_poll_defers_reentrant_detach(monkeypatch, trace_module, target):
    monitor = trace_module.KernelTrace
    events = []
    continued = threading.Event()

    class Recorder:
        @classmethod
        def open(cls, source, device, comm_id):
            recorder = cls()
            recorder.bus_id = device
            recorder.groups = set()
            return recorder

        def attach(self, comm_id):
            self.groups.add(comm_id)

        def write(self, batches):
            for comm_id, payload in batches:
                assert comm_id in self.groups
                events.append(("write", int(comm_id), payload))

        def detach(self, comm_id):
            self.groups.remove(comm_id)
            events.append(("detach", int(comm_id)))

    class Source(TraceSource):
        poll_interval_ms = 2

        def __init__(self, identity):
            self.identity = identity
            self.polled = False

        def calibration(self):
            return dict(device=self.identity)

        def synchronize(self):
            raise AssertionError("the caller already synchronized")

        def drain_production_batches(self, bus_id, closing=False):
            assert bus_id == self.identity
            if closing:
                events.append(("drain", self.identity, True))
                return [(str(self.identity), b"final\n")]
            if self.polled:
                return []
            self.polled = True
            events.append(("drain", self.identity, False))
            if self.identity == 1:
                # Model a Buffer finalizer running while the native binding returns this batch.
                monitor.detach(target, str(target), synchronized=True)
            if self.identity == 3:
                continued.set()
            return [(str(self.identity), b"poll\n")]

    monkeypatch.setattr(trace_module, "_TraceRecorder", Recorder)
    try:
        with monitor._lock:
            for identity in (1, 2, 3):
                assert monitor.attach(Source(identity), str(identity)) == identity
            worker = monitor._thread

        assert continued.wait(2), "polling did not reach the surviving source"
        with monitor._lock:
            assert worker is monitor._thread and worker.is_alive()
            assert target not in monitor._sources
            assert events.index(("write", 1, b"poll\n")) < events.index(("drain", target, True))
            assert events.index(("write", target, b"final\n")) < events.index(("detach", target))
            if target == 2:
                assert ("drain", target, False) not in events
    finally:
        with monitor._lock:
            for identity in tuple(monitor._sources):
                monitor.detach(identity, str(identity), synchronized=True)


def test_production_attach_defers_reentrant_detach(monkeypatch, trace_module):
    monitor = trace_module.KernelTrace
    events = []

    class Recorder:
        bus_id = 0

        def __init__(self):
            self.groups = set()
            self.closed = False

        def attach(self, comm_id):
            if comm_id == "2":
                # Model the previous Buffer finalizing during new-group file creation.
                monitor.detach(1, "1", synchronized=True)
                if self.closed:
                    raise OSError("trace directory closed during attach")
            self.groups.add(comm_id)
            events.append(("attach", comm_id))

        def write(self, batches):
            pass

        def detach(self, comm_id):
            self.groups.remove(comm_id)
            self.closed = not self.groups
            events.append(("detach", comm_id))

    recorder = Recorder()
    monkeypatch.setattr(trace_module._TraceRecorder, "open", lambda *args: recorder)
    source = TraceSource()
    assert monitor.attach(source, "1") == 1
    assert monitor.attach(source, "2") == 1
    assert events == [("attach", "1"), ("attach", "2"), ("detach", "1")]
    assert recorder.groups == {"2"} and not recorder.closed
    monitor.detach(1, "2", synchronized=True)
    assert recorder.closed


def measure_api_windows(args, operations, consume, synchronize, barrier):
    """Include the final device sync in each window, excluding warmup and rank alignment."""
    timings = {}
    for name, operation in zip(PERF_OPS, operations):
        for _ in range(args.warmup):
            consume(operation())
        timings[name] = []
        for _ in range(args.windows):
            synchronize()
            barrier()
            started = time.perf_counter_ns()
            for _ in range(args.iterations):
                consume(operation())
            synchronize()
            timings[name].append((time.perf_counter_ns() - started) / args.iterations)
    return timings


def assert_npu_trace_write_failure(trace_entry, comm_id, trace_dir):
    import errno
    from unittest.mock import patch

    recorder = trace_entry["recorder"]
    ring = recorder.groups[comm_id]
    active_fd = ring.active
    assert active_fd is not None and not ring.failed
    path = trace_dir / ring.names[ring.index]
    original = path.read_bytes()
    assert original.endswith(b"\n")
    line = original[original.rfind(b"\n", 0, len(original) - 1) + 1 :]
    assert line.startswith(b"{")

    real_write = os.write
    partial_write = False
    failed_writes = 0

    def write_with_fault(fd, data):
        nonlocal partial_write, failed_writes
        if fd != active_fd:
            return real_write(fd, data)
        if not partial_write:
            count = real_write(fd, data[:1])
            assert count == 1
            partial_write = True
            return count
        failed_writes += 1
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    with patch.object(os, "write", write_with_fault), pytest.raises(OSError) as error:
        recorder.write([(comm_id, line)])
    assert error.value.errno == errno.ENOSPC
    assert partial_write and failed_writes >= 4
    assert ring.failed and ring.size == len(original)
    assert path.read_bytes() == original


def configure_npu_reference(args):
    args.dtype, args.seed = "bf16", 20260823
    # The golden reference uses a positive channel count. Leave args.aiv unchanged for native default selection.
    args.num_aiv, args.expert_alignment = args.aiv or DEFAULT_NPU_AIV, 1
    args.num_channels = args.notify_aiv or args.num_aiv


def npu_worker(args):
    """Use the installed wheel. CPU references and assertions stay outside timing."""
    import datetime
    import errno
    from contextlib import ExitStack
    from types import SimpleNamespace
    import warnings
    from unittest.mock import Mock, patch
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    import deep_ep
    from deep_ep.backends.global_clos import ElasticBuffer
    from deep_ep.utils.kernel_trace import KernelTrace, _recorder_enabled

    sys.path.insert(0, str(ROOT / "tests/clos"))
    import common as golden

    api_version = getattr(args, "api_version", "v2")
    trace_fault = getattr(args, "trace_fault", None)
    legacy_buffer = api_version == "v1"
    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == args.ep_size
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if args.nnodes > 1:
        local_size = args.ep_size // args.nnodes
        if (
            int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != local_size
            or not 0 <= local_rank < local_size
            or rank != args.node_rank * local_size + local_rank
        ):
            raise ValueError("torchrun rank layout does not match the trace test configuration")
    torch.set_num_threads(1)
    torch.npu.set_device(args.first_device + local_rank)
    group_timeout = args.rendezvous_timeout if args.nnodes > 1 else 300
    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=group_timeout))
    configure_npu_reference(args)
    routes = [golden._make_topk_idx(peer, args) for peer in range(args.ep_size)]
    source = golden._make_dispatch_x(rank, args)
    weights_cpu = golden._make_weights(rank, args)
    x, idx, weights = source.to("npu"), routes[rank].to("npu"), weights_cpu.to("npu")
    if legacy_buffer:
        from deep_ep.backends.direct import Config
        from deep_ep.backends.global_clos import Buffer

        num_experts = args.ep_size * args.experts_per_rank
        cached_x = golden._make_dispatch_x(rank, args, delta=1).to("npu")
        config = Config(args.aiv)
        workspace_bytes = config.get_nvl_buffer_size_hint(args.hidden * 2, args.ep_size, num_tokens=args.num_tokens)
    trace_enabled = _recorder_enabled()
    trace_mode = "production" if trace_enabled else "off"
    started = time.perf_counter_ns()
    with ExitStack() as startup:
        if trace_fault in ("bad-log-dir", "thread-start"):
            startup_warnings = startup.enter_context(warnings.catch_warnings(record=True))
            warnings.simplefilter("always", RuntimeWarning)
        if trace_fault == "thread-start":
            start_thread = threading.Thread.start

            def start_with_fault(thread):
                if thread.name == "deepep-kernel-trace":
                    raise RuntimeError("injected Trace thread start failure")
                return start_thread(thread)

            startup.enter_context(patch.object(threading.Thread, "start", start_with_fault))
        if legacy_buffer:
            buffer = Buffer(dist.group.WORLD, num_nvl_bytes=workspace_bytes, explicitly_destroy=True, transport="udma")
        else:
            buffer = ElasticBuffer(
                dist.group.WORLD,
                num_max_tokens_per_rank=args.num_tokens,
                hidden=args.hidden,
                num_topk=args.num_topk,
                explicitly_destroy=True,
                transport="udma",
            )
    init_ns = time.perf_counter_ns() - started
    if trace_fault in TRACE_STARTUP_FAULTS:
        assert buffer._kernel_trace is None and buffer._trace_session is None
        assert not KernelTrace._sources and KernelTrace._thread is None
    if trace_fault in ("bad-log-dir", "thread-start"):
        cause = f"[Errno {errno.ENOTDIR}]" if trace_fault == "bad-log-dir" else "injected Trace thread start failure"
        assert any(
            "KernelTrace logging unavailable:" in str(w.message) and cause in str(w.message) for w in startup_warnings
        ), [str(w.message) for w in startup_warnings]
    trace_entry = KernelTrace._sources.get(buffer._kernel_trace)

    if legacy_buffer:
        dispatch_options = dict(config=config, async_finish=True, zero_copy=False, allocate_on_comm_stream=False)

        def dispatch(handle=None):
            layout = None
            if handle is None:
                layout = buffer.get_dispatch_layout(idx, num_experts, config=config, async_finish=True)
                result = buffer.dispatch(
                    x,
                    num_tokens_per_rank=layout[0],
                    num_tokens_per_expert=layout[2],
                    is_token_in_rank=layout[3],
                    topk_idx=idx,
                    topk_weights=weights,
                    expert_alignment=1,
                    previous_event=layout[-1],
                    notify_num_sms=args.notify_aiv,
                    **dispatch_options,
                )
            else:
                result = buffer.dispatch(cached_x, handle=handle, **dispatch_options)
            # Keep layout tensors alive through the consumer dependency, as in the V1 benchmark.
            return result, layout, result[-1]
    else:

        def dispatch(handle=None):
            return buffer.dispatch(
                x,
                topk_idx=idx if handle is None else None,
                topk_weights=weights if handle is None else None,
                num_experts=args.ep_size * args.experts_per_rank,
                handle=handle,
                num_sms=args.aiv,
                notify_num_sms=args.notify_aiv if handle is None else None,
                expert_alignment=1,
                async_with_compute_stream=True,
            )

    def consume(result):
        # Preserve the normal consumer dependency; this is a stream wait, not CPU synchronization.
        result[-1].current_stream_wait()
        return result

    fresh = consume(dispatch())
    torch.npu.synchronize()
    if legacy_buffer:
        fresh = fresh[0]
    ref = golden._dispatch_reference(rank, args)
    for actual, key in zip(fresh[:3], ("recv_x", "recv_topk_idx", "recv_topk_weights")):
        golden._assert_equal(key, actual, ref[key])
    if legacy_buffer:
        golden._assert_equal("expert counts", torch.tensor(fresh[3], dtype=torch.int32), ref["expert_counts"])
    handle = fresh[4] if legacy_buffer else fresh[3]
    owned, recv_weights = fresh[0].clone(), fresh[2].clone()
    cached = consume(dispatch(handle))
    torch.npu.synchronize()
    cached_ref = ref["recv_x"]
    if legacy_buffer:
        cached = cached[0]
        cached_ref = golden._dispatch_reference(rank, args, delta=1)["recv_x"]
        assert all(value is None for value in cached[1:5]), "payload-only cached dispatch returned metadata"
    golden._assert_equal("cached dispatch", cached[0], cached_ref)

    if legacy_buffer:

        def combine(weighted):
            return buffer.combine(
                owned,
                handle,
                topk_weights=recv_weights if weighted else None,
                config=config,
                combine_num_sms=args.combine_aiv,
                reduce_num_sms=args.reduce_aiv,
                async_finish=True,
                allocate_on_comm_stream=False,
            )
    else:

        def combine(weighted):
            return buffer.combine(
                owned,
                handle,
                topk_weights=recv_weights if weighted else None,
                num_sms=args.aiv,
                combine_num_sms=args.combine_aiv,
                reduce_num_sms=args.reduce_aiv,
                async_with_compute_stream=True,
            )

    expected = torch.zeros_like(source, dtype=torch.float32)
    for peer in range(args.ep_size):
        mask = (routes[rank] >= peer * args.experts_per_rank) & (routes[rank] < (peer + 1) * args.experts_per_rank)
        expected[mask.any(1)] += source[mask.any(1)].float()
    for weighted in (False, True):
        skewed_combine = trace_fault == "late-completion" and not weighted
        if skewed_combine and rank == 0:
            dist.barrier()
            time.sleep(0.8)
        result = consume(combine(weighted))
        if skewed_combine and rank != 0:
            dist.barrier()
            time.sleep(0.2)
        torch.npu.synchronize()
        golden._assert_equal("combine payload", result[0], expected.to(torch.bfloat16))
        if weighted:
            expected_weights = weights_cpu.clone()
            expected_weights[routes[rank] == -1] = 0
            golden._assert_equal("combine weights", result[1], expected_weights)
        else:
            assert result[1] is None

    timings = measure_api_windows(
        args,
        (dispatch, lambda: dispatch(handle), lambda: combine(False), lambda: combine(True)),
        consume,
        torch.npu.synchronize,
        dist.barrier,
    )
    manifest = dict(
        rank=rank,
        api_version=api_version,
        pid=os.getpid(),
        wheel=deep_ep.__file__,
        init_ns=init_ns,
        timings_ns=timings,
        recv_rows=owned.size(0),
        handle_id=getattr(handle, "_trace_handle_id", None),
        precision_passed=True,
        trace_mode=trace_mode,
        trace_comm_id=buffer._trace_session.fields["comm_id"] if buffer._trace_session is not None else None,
        trace_ring_active=buffer._kernel_trace is not None,
        trace_slots=trace_entry["slots"] if trace_entry else 0,
    )
    started = time.perf_counter_ns()
    if trace_fault == "log-write-error" and rank == 0:
        assert trace_entry is not None
        with KernelTrace._lock:
            KernelTrace._drain(trace_entry)
            assert_npu_trace_write_failure(trace_entry, manifest["trace_comm_id"], args.output / "trace")
    if trace_fault == "close-sync":
        assert trace_entry is not None
        sync_error = Mock(side_effect=RuntimeError("injected Trace close synchronization failure"))
        source = trace_entry["source"]
        shutdown_thread = threading.current_thread()
        shutdown_scans = []

        def drain_with_evidence(bus_id, closing):
            if threading.current_thread() is shutdown_thread:
                shutdown_scans.append((closing, sync_error.called))
            return source.drain_production_batches(bus_id, closing)

        with KernelTrace._lock:
            trace_entry["source"] = SimpleNamespace(
                synchronize=sync_error, drain_production_batches=drain_with_evidence
            )
        with pytest.warns(RuntimeWarning, match="KernelTrace device synchronization failed during close"):
            KernelTrace.shutdown()
        sync_error.assert_called_once_with()
        assert shutdown_scans == [(False, False), (True, True)], shutdown_scans
        assert not KernelTrace._sources and KernelTrace._thread is None
    buffer.destroy()  # Flush/close trace before the controller validates logs.
    manifest["destroy_and_drain_ns"] = time.perf_counter_ns() - started
    (args.output / f"rank{rank}.json").write_text(json.dumps(manifest, indent=2))
    dist.destroy_process_group()


def npu_parser():
    import argparse

    parser = argparse.ArgumentParser(description="KernelTrace real-NPU metadata and trace off/on acceptance")
    parser.add_argument("--npu", action="store_true")
    parser.add_argument(
        "--trace-fault",
        choices=NPU_TRACE_FAULTS,
        help="run one real-NPU trial with a controlled Trace fault (not a performance acceptance)",
    )
    parser.add_argument(
        "--api-version",
        choices=("v1", "v2"),
        default="v2",
        help="Buffer API used for ordinary acceptance (default: v2)",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nnodes", type=int, choices=range(1, 33), default=1, metavar="N")
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", help="reachable node 0 address for multi-node acceptance")
    parser.add_argument("--master-port", type=int, default=29500, help="coordinator port; torchrun uses port + 1")
    parser.add_argument("--run-id", help="same unique suite name on every node")
    parser.add_argument("--rendezvous-timeout", type=int, default=300)
    parser.add_argument("--collection-timeout", type=int, default=600)
    for name, default in dict(
        ep_size=4,
        first_device=0,
        num_tokens=2048,
        hidden=6144,
        num_topk=8,
        experts_per_rank=32,
        aiv=DEFAULT_NPU_AIV,
        notify_aiv=32,
        combine_aiv=0,
        reduce_aiv=32,
        pairs=6,
        windows=3,
        iterations=100,
        warmup=10,
        timeout=1800,
        trace_slots=0,
    ).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    return parser


@pytest.mark.parametrize("requested,effective", ((0, 32), (32, 32), (24, 24)))
def test_npu_reference_uses_effective_aiv(tmp_path, requested, effective):
    args = npu_parser().parse_args(["--npu", "--aiv", str(requested), "--output", str(tmp_path)])
    configure_npu_reference(args)
    assert args.num_aiv == effective
    assert args.num_channels == 32
    assert args.aiv == requested


def run_npu_process(command, destination, env, log, timeout):
    import signal

    # torchrun owns the workers. On timeout, terminate this run's process group only.
    with subprocess.Popen(
        command, cwd=destination, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    ) as process:
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        if code:
            raise RuntimeError(f"NPU worker exited {code}; see {destination / 'run.log'}")


def validate_npu_topology(args):
    import re

    if not 0 <= args.node_rank < args.nnodes:
        raise ValueError("--node-rank must be in [0, nnodes)")
    if args.nnodes == 1:
        return
    if args.ep_size % args.nnodes or not 1 <= args.ep_size // args.nnodes <= 16:
        raise ValueError("--nnodes must divide --ep-size with 1..16 local ranks")
    if not args.master_addr or not args.master_addr.strip():
        raise ValueError("multi-node trace tests require --master-addr")
    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.run_id):
        raise ValueError("multi-node trace tests require the same valid --run-id on every node")
    if not 1 <= args.master_port <= 65534 or min(args.rendezvous_timeout, args.collection_timeout) <= 0:
        raise ValueError("--master-port must be in [1, 65534] and timeouts must be positive")


def run_npu_acceptance(args):
    args._created_output = False
    try:
        validate_npu_topology(args)
        if args.trace_slots not in (0, 128):
            raise ValueError("production uses 128 trace slots")
        args.trace_slots = 128
        return _run_npu_acceptance(args)
    except Exception as error:
        # Do not modify an existing output directory rejected by the initial mkdir.
        if getattr(args, "_created_output", False):
            (args.output / "acceptance.json").write_text(json.dumps(dict(passed=False, error=str(error)), indent=2))
        raise


def launch_npu_trial(args, destination, mode, *, trial_name=None):
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "DEEPEP_CLOS_PROFILE_COMBINE_NOTIFY",
        "DEEPEP_TRACE_DIR",
        "DEEPEP_TRACE_RECORDER_ENABLE",
        "DEEPEP_TRACE_DIAGNOSTIC_MODE",
        "DEEPEP_TRACE_DIAGNOSTIC_TIMING",
        "DEEPEP_TRACE_SLOTS",
    ):
        env.pop(key, None)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if mode != "off":
        env["DEEPEP_TRACE_RECORDER_ENABLE"] = "1"
        env["DEEPEP_TRACE_DIR"] = str(destination / "trace")
    trace_fault = getattr(args, "trace_fault", None)
    if trace_fault:
        env.update(DEEPEP_TRACE_POLL_INTERVAL_MS="2", DEEPEP_TRACE_TIMEOUT_MS="10000")
    if trace_fault == "late-completion":
        env.update(DEEPEP_TRACE_TIMEOUT_MS="30", ASCEND_LAUNCH_BLOCKING="0")
    elif trace_fault == "bad-native-config":
        env["DEEPEP_TRACE_POLL_INTERVAL_MS"] = "0"
    command = [sys.executable, "-m", "torch.distributed.run"]
    if args.nnodes == 1:
        command += ["--standalone", "--nnodes=1"]
    else:
        command += [
            "--max-restarts=0",
            f"--nnodes={args.nnodes}",
            f"--node-rank={args.node_rank}",
            "--rdzv-backend=static",
            f"--rdzv-id={args.run_id}_{trial_name}",
            f"--master-addr={args.master_addr}",
            f"--master-port={args.master_port + 1}",
            f"--rdzv-conf=timeout={args.rendezvous_timeout}",
        ]
    command += [
        f"--nproc-per-node={args.ep_size // args.nnodes}",
        str(Path(__file__).resolve()),
        "--worker",
        "--output",
        str(destination),
    ]
    for key, value in vars(args).items():
        if type(value) is int and not key.startswith("_"):
            command += ["--" + key.replace("_", "-"), str(value)]
    if getattr(args, "api_version", "v2") == "v1":
        command += ["--api-version", "v1"]
    if trace_fault:
        command += ["--trace-fault", trace_fault]
    print(f"RUN {destination.name}", flush=True)
    with (destination / "run.log").open("w") as log:
        run_npu_process(command, destination, env, log, args.timeout)


def npu_trial_values(args, manifests):
    return {
        op: statistics.median(max(m["timings_ns"][op][w] for m in manifests) for w in range(args.windows))
        for op in PERF_OPS
    }


def assert_npu_trace_late_completion(trace):
    combine_op = COMM_COMBINE_KERNEL
    events = {}
    for path in trace.glob("kernel-trace-*.json"):
        for row in iter_production_trace(path):
            if row["rank"] != 0 and row["op_name"] == combine_op and row["op_count"] == 0:
                events.setdefault((row["rank"], row["gid"]), []).append(row["type"])
    if not any(kinds == ["BEGIN", "END"] for kinds in events.values()):
        raise AssertionError(f"op {combine_op}: no first Combine recorded a begin timeout and completion: {events}")


def run_npu_trace_fault(args):
    validate_npu_topology(args)
    if args.nnodes != 1:
        raise ValueError("--trace-fault requires a single-node production trial")
    if args.windows < 1 or args.iterations < 1 or args.warmup < 0:
        raise ValueError("--trace-fault requires positive windows and iterations, and non-negative warmup")
    if args.trace_fault == "late-completion" and args.ep_size < 2:
        raise ValueError("--trace-fault late-completion requires at least two ranks")
    if args.trace_fault == "slot-reuse":
        args.iterations = max(args.iterations, 128 // len(PERF_OPS) + 1)
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    trace = destination / "trace"
    sentinel = "trace path must remain a file\n"
    if args.trace_fault == "bad-log-dir":
        trace.write_text(sentinel, encoding="utf-8")

    launch_npu_trial(args, destination, "production")
    manifests = [
        json.loads((destination / f"rank{rank}.json").read_text(encoding="utf-8")) for rank in range(args.ep_size)
    ]
    assert all(m["rank"] == rank and m["precision_passed"] for rank, m in enumerate(manifests))
    if args.trace_fault in TRACE_STARTUP_FAULTS:
        assert all(not m["trace_ring_active"] and m["trace_comm_id"] is None for m in manifests)
        assert not any(path.stat().st_size for path in destination.rglob("kernel-trace-*.json"))
        if args.trace_fault == "bad-log-dir":
            assert trace.read_text(encoding="utf-8") == sentinel
        if args.trace_fault == "bad-native-config":
            worker_log = (destination / "run.log").read_text(encoding="utf-8", errors="replace")
            assert (
                "DeepEP kernel trace disabled: DEEPEP_TRACE_POLL_INTERVAL_MS must be a positive integer" in worker_log
            )
    else:
        validate_production_trace(trace, manifests, args)
        if args.trace_fault == "late-completion":
            assert_npu_trace_late_completion(trace)
        elif args.trace_fault == "slot-reuse":
            assert_npu_trace_slot_reuse(trace, args.ep_size)
    (destination / "fault.json").write_text(
        json.dumps(dict(passed=True, scenario=args.trace_fault, ranks=args.ep_size), indent=2), encoding="utf-8"
    )
    print(f"PASS {args.trace_fault}: see {destination / 'fault.json'}", flush=True)
    return True


def npu_run_trial(args, destination, mode):
    destination.mkdir()
    launch_npu_trial(args, destination, mode)
    manifests = [json.loads((destination / f"rank{rank}.json").read_text()) for rank in range(args.ep_size)]
    return manifests, npu_trial_values(args, manifests)


def collect_npu_trace_trial(args, destination, mode, peer):
    from stage_metrics import file_identity

    local = multinode_result_directory(destination, 0) if args.node_rank == 0 else destination
    local.mkdir(parents=True)
    peer.settimeout(args.rendezvous_timeout)
    peer.require_both(f"{destination.name}/ready")
    peer.settimeout(args.timeout + args.collection_timeout)
    error, artifacts = None, []
    try:
        launch_npu_trial(args, local, mode, trial_name=destination.name)
        local_size = args.ep_size // args.nnodes
        start = args.node_rank * local_size
        paths = [local / "run.log", *(local / f"rank{r}.json" for r in range(start, start + local_size))]
        trace = sorted(local.rglob("kernel-trace-*.json"))
        if any(local.rglob("kernel-*.jsonl")) or any(p.parent != local / "trace" for p in trace):
            raise ValueError("unexpected trace output in the production trial")
        for path in paths + trace:
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"missing or invalid trial artifact: {path}")
            if args.node_rank != 0:
                identity = file_identity(path)
                artifacts.append(
                    dict(relative=path.relative_to(local).as_posix(), size=identity["size"], sha256=identity["sha256"])
                )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    peer.require_both(f"{destination.name}/completed", error)
    peer.collect(destination, artifacts, args.collection_timeout)


def multinode_trial_manifests(args, destination, mode):
    local_size = args.ep_size // args.nnodes
    manifests = []
    for rank in range(args.ep_size):
        path = multinode_result_directory(destination, rank // local_size) / f"rank{rank}.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (
            type(manifest.get("rank")) is not int
            or manifest["rank"] != rank
            or manifest.get("api_version") != args.api_version
            or manifest.get("precision_passed") is not True
            or manifest.get("trace_mode") != mode
            or manifest.get("trace_ring_active") is not (mode == "production")
        ):
            raise ValueError(f"invalid worker result: {path}")
        manifests.append(manifest)
    return manifests


def npu_production_trial(args, destination, enabled, peer):
    mode = "production" if enabled else "off"
    if peer is not None:
        collect_npu_trace_trial(args, destination, mode, peer)
        peer.settimeout(args.collection_timeout)
    values, error = None, None
    try:
        if args.node_rank == 0:
            if peer is None:
                manifests, values = npu_run_trial(args, destination, mode)
                trace = destination / "trace"
            else:
                manifests = multinode_trial_manifests(args, destination, mode)
                values = npu_trial_values(args, manifests)
                trace = destination
            if any(destination.rglob("kernel-*.jsonl")):
                raise AssertionError("production acceptance unexpectedly produced developer logs")
            if enabled:
                validate_production_trace(trace, manifests, args)
            elif any(m["trace_ring_active"] for m in manifests) or any(destination.rglob("kernel-trace-*.json")):
                raise AssertionError("trace-off run unexpectedly enabled collection")
    except Exception as exc:
        if peer is None:
            raise
        error = f"{type(exc).__name__}: {exc}"
    if peer is not None:
        peer.require_both(f"{destination.name}/validated", error)
    return values


def _run_npu_acceptance(args):
    if args.pairs < 6 or args.windows < 1 or args.iterations < 32 or args.warmup < 1:
        raise ValueError("require pairs>=6, windows>=1, iterations>=32, warmup>=1")
    args.output = args.output.resolve()
    if args.nnodes > 1:
        args.output.mkdir(parents=True, exist_ok=True)
        args.output /= f"node{args.node_rank}"
    args.output.mkdir(parents=True, exist_ok=False)
    args._created_output = True
    trace_timing_env = {
        name: os.environ.get(name) for name in ("DEEPEP_TRACE_POLL_INTERVAL_MS", "DEEPEP_TRACE_TIMEOUT_MS")
    }
    config = dict(vars(args), trace_timing_env=trace_timing_env)
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2))
    peer = None
    try:
        if args.nnodes > 1:
            clos_dir = str(ROOT / "benchmarks/clos")
            if clos_dir not in sys.path:
                sys.path.insert(0, clos_dir)
            from bandwidth_multinode import PeerGroup
            from stage_metrics import file_identity

            peer = PeerGroup.connect(
                args.master_addr, args.master_port, args.node_rank, args.rendezvous_timeout, args.nnodes
            )
            peer.settimeout(args.rendezvous_timeout)
            contract = {k: v for k, v in config.items() if k not in ("node_rank", "first_device", "output")}
            source_files = (
                Path(__file__),
                ROOT / "tests/clos/common.py",
                ROOT / "benchmarks/clos/route_workloads.py",
                ROOT / "benchmarks/clos/bandwidth_multinode.py",
            )
            contract["source_sha256"] = [file_identity(path)["sha256"] for path in source_files]
            if any(other != contract for other in peer.exchange_all("trace_config", contract)):
                raise ValueError("multi-node trace test configuration or source differs between nodes")
        passed = run_npu_acceptance_pairs(args, peer)
        if peer is not None:
            passed = peer.exchange_all("trace_acceptance", passed)[0]
        return passed
    finally:
        if peer is not None:
            peer.close()


def run_npu_acceptance_pairs(args, peer):
    runs = []
    for pair in range(args.pairs):
        # Fresh processes avoid inherited native singleton/env state; counterbalance thermal/order effects.
        for enabled in (False, True) if pair % 2 == 0 else (True, False):
            destination = args.output / f"pair{pair:02d}_{'on' if enabled else 'off'}"
            values = npu_production_trial(args, destination, enabled, peer)
            if args.node_rank == 0:
                runs.append(dict(pair=pair, enabled=enabled, ns_per_api=values))
                (args.output / "runs.json").write_text(json.dumps(runs, indent=2))
    if args.node_rank != 0:
        return None
    results = {
        op: overhead_result(
            [r["ns_per_api"][op] for r in runs if not r["enabled"]],
            [r["ns_per_api"][op] for r in runs if r["enabled"]],
        )
        for op in PERF_OPS
    }
    passed = all(result["status"] == "PASS" for result in results.values())
    report = dict(passed=passed, metadata_passed=True, precision_passed=True, operations=results)
    (args.output / "acceptance.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return passed


@pytest.mark.skipif(os.environ.get("DEEPEP_RUN_TRACE_NPU") != "1", reason="opt-in real NPU acceptance")
def test_npu_metadata_and_overhead(tmp_path):
    args = npu_parser().parse_args(["--npu", "--output", str(tmp_path / "acceptance")])
    assert run_npu_acceptance(args), "not all operations demonstrate <1% overhead; inspect acceptance.json"


@pytest.mark.skipif(os.environ.get("DEEPEP_RUN_TRACE_NPU_FAULTS") != "1", reason="opt-in real NPU Trace fault trials")
@pytest.mark.parametrize("trace_fault", NPU_TRACE_FAULTS)
def test_npu_trace_fault_on_device(tmp_path, trace_fault):
    args = npu_parser().parse_args(
        [
            "--output",
            str(tmp_path / trace_fault),
            "--trace-fault",
            trace_fault,
            "--warmup",
            "0",
            "--windows",
            "1",
            "--iterations",
            "1",
        ]
    )
    assert run_npu_trace_fault(args)


if __name__ == "__main__":
    arguments = npu_parser().parse_args()
    if arguments.worker:
        npu_worker(arguments)
    elif arguments.npu:
        run = run_npu_trace_fault if arguments.trace_fault else run_npu_acceptance
        sys.exit(0 if run(arguments) else 1)
    else:
        raise SystemExit("use --npu, or run this file with pytest for CPU protocol tests")
