"""CPU protocol checks; device atomic visibility and latency still need a 16-NPU run."""

import shutil
import subprocess
import csv
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.utils.cpp import cpp_functions

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = ROOT / "deep_ep/include"


def build_sender(source_tree, out, packed, capacity):
    """Use the same CPU DMA capture fixture with source from either Git revision."""
    include = Path(source_tree) / "deep_ep/include"
    out.mkdir(parents=True, exist_ok=True)
    text = (include / "deep_ep/impls/ep/dispatch_ep16.hpp").read_text()
    functions = cpp_functions(
        text,
        "ep16_read_local_field",
        "ep16_publish_counts",
        "ep16_forward_counts",
        "ep16_send_packets",
        "ep16_relay_packet_tiles",
    )
    (out / "actual_sender.inc").write_text(functions)
    binary = out / "sender"
    cmd = [
        shutil.which("c++") or "c++",
        "-std=c++17",
        "-O2",
        "-I" + str(include),
        "-I" + str(out),
        f"-DGROUP4_CAPTURE_CAPACITY={capacity}",
    ]
    if packed:
        cmd.append("-DDEEPEP_EP16_PACKED_TILE4=1")
    subprocess.run(cmd + [str(Path(__file__).with_name("packed_tile4_sender.cpp")), "-o", str(binary)], check=True)
    return binary


def test_sender_escapes_and_incomplete_tiles(tmp_path):
    binary = build_sender(ROOT, tmp_path, True, 64)
    # Repeats cross the 7-bit ordinal limit, including mixed and partial tiles.
    # A second source has masked routes and a different length; 14 are empty.
    routes = [[[0] * 8 for _ in range(41)], [[-1] * 8, [24, 25, 146, 168, 1, 2, 3, 4]]] + [[] for _ in range(14)]
    raw = (
        " ".join(str(len(rank)) for rank in routes)
        + "\n"
        + "\n".join(" ".join(map(str, row)) for rank in routes for row in rank)
    )
    events = subprocess.check_output([str(binary), "events"], input=raw, text=True, timeout=30)
    data = [e for e in csv.DictReader(io.StringIO(events)) if e["kind"] == "0"]
    assert {int(e["bytes"]) // int(e["rows"]) for e in data} == {3712, 4096}
    assert all(e["src"] == e["origin"] for e in data)


@pytest.mark.parametrize("packed", [False, True])
def test_partial_snapshots_across_three_banks(tmp_path, packed):
    source = (INCLUDE / "deep_ep/impls/ep/dispatch_ep16.hpp").read_text()
    (tmp_path / "actual_receiver.inc").write_text(cpp_functions(source, "ep16_receive_full_packets"))
    (tmp_path / "actual_reset.inc").write_text(cpp_functions(source, "reset_token"))
    binary = tmp_path / "receiver"
    cmd = [shutil.which("c++") or "c++", "-std=c++17", "-O1", "-fsanitize=address,undefined"]
    if packed:
        cmd.append("-DDEEPEP_EP16_PACKED_TILE4=1")
    subprocess.run(
        cmd
        + [
            "-I" + str(INCLUDE),
            "-I" + str(tmp_path),
            str(Path(__file__).with_name("packed_tile4_receiver.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True, timeout=30)


@pytest.mark.parametrize("supported", [False, True])
def test_mixed_native_support_rejects_all_ranks(monkeypatch, supported):
    from deep_ep import _runtime

    native = SimpleNamespace(
        Runtime=lambda *a: pytest.fail("entered native startup"),
        runtime_busy=lambda: False,
        ep16_packed_tile4_protocol=int(supported),
    )
    monkeypatch.setattr(_runtime, "require_native", lambda _: native)
    monkeypatch.setattr(_runtime, "npu_api", lambda: SimpleNamespace(current_device=lambda: 0))
    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://127.0.0.1:19091")
    monkeypatch.setattr(_runtime, "_OWNER", None)
    monkeypatch.setenv("DEEPEP_LL_BACKEND", "rdma")
    monkeypatch.setenv("DEEPEP_EP16_PACKED_TILE4", "1")
    group = _runtime.StoreGroup(None, 0, 16, prefix="packed-test")

    def gather(values, label):
        assert label == "runtime configuration"
        assert values[-1] >> 32 == (1 if supported else 2)
        peer = (values[-1] & 0xFFFFFFFF) | ((2 if supported else 1) << 32)
        return [values] * 15 + [[*values[:-1], peer]]

    monkeypatch.setattr(group, "all_gather", gather)
    with pytest.raises(ValueError, match="Ranks disagree"):
        _runtime.Runtime(group, 2 << 20)
