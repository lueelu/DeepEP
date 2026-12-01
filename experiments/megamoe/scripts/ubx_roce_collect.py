"""Read one UBX node's kernel and SHMEM evidence. May be streamed to python3 -."""

import argparse
from collections import Counter
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import platform
import re
import socket
import stat
import subprocess


BDF = re.compile(r"(?<![\da-f:])[\da-f]{4}:[\da-f]{2}:[01][\da-f]\.[0-7](?![\da-f])", re.I)
ENABLE = re.compile(r"\b(?:ROCE_CMD_)?ENABLE_HYPER_ROCE_QP\b", re.I)
FAIL = re.compile(r"\bfail(?:ed|s|ure)?\b|\btime(?:d[ -]+out|out)\b|\bunsuccessful\b", re.I)
ERROR_CODE = re.compile(r"\b(?:err(?:or)?|ret(?:urn)?|rc|errno|status)\s*[=:(\[]\s*(-?(?:0x[\da-f]+|\d+))\b", re.I)
CMDQ = re.compile(r"cmd[_ -]?q", re.I)
PCIE = re.compile(r"\bAER:|\bPCIe Bus Error\b", re.I)
TRANSPORT = re.compile(r"channel|qpn|qp[_ ]?(?:num|id|idx|index)|\bqp\s*[=:]|[sd]?gid|\bpeer(?:rank)?\b", re.I)
INIT = re.compile(r"\baclshmemx_init_attr\b|\bsetup_heap\b|\btransport connect failed\b", re.I)
RANK = re.compile(r"rank(?:id)?[\s_:=\[(]*\d+", re.I)
# Ascend plog uses YYYY-MM-DD-HH:MM:SS.mmm.uuu. Also accept ISO timestamps.
STAMP = re.compile(r"(\d{4}-\d\d-\d\d)[ T-](\d\d:\d\d:\d\d)(?:[.,](\d{1,6})(?:\.(\d{3}))?)?(Z|[+-]\d\d:?\d\d)?")
JOURNAL_LINES = 5000
LOG_BYTES = 2 * 1024 * 1024
SAMPLES_PER_KIND = 24
DIRECTORY_ENTRIES = 1024
LOG_FILES = 32


def command(argv, timeout=10):
    try:
        result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=dict(os.environ, LC_ALL="C"), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        return "partial", (exc.stdout or b"").decode("utf-8", "replace"), "command timed out"
    except OSError as exc:
        return "unavailable", "", str(exc)
    output = result.stdout.decode("utf-8", "replace")
    detail = result.stderr.decode("utf-8", "replace").strip()[:2000]
    if result.returncode:
        return "partial" if output.strip() else "unavailable", output, f"exit {result.returncode}: {detail}"
    return "partial" if detail else "ok", output, detail


def log_time(line):
    m = STAMP.search(line[:256])
    if not m:
        return None
    day, clock, fraction, micros, zone = m.groups()
    try:
        value = datetime.fromisoformat(day + "T" + clock + "." + ((fraction or "") + (micros or "")).ljust(6, "0")[:6]
                                      + ("+00:00" if zone == "Z" else zone or ""))
        return value.astimezone().replace(tzinfo=None) if value.tzinfo else value
    except ValueError:
        return None


def event_kind(line):
    if ENABLE.search(line):
        codes = (m[1] for m in ERROR_CODE.finditer(line))
        if FAIL.search(line) or any(int(c, 16 if "x" in c.lower() else 10) != 0 for c in codes):
            return "enable_failure"
        return "enable_mention"
    if CMDQ.search(line):
        return "cmdq_context"
    if PCIE.search(line):
        return "pcie_context"
    if INIT.search(line):
        return "shmem_init"
    if TRANSPORT.search(line):
        return "transport_failure" if FAIL.search(line) else "transport"
    if RANK.search(line):
        return "rank"
    return None


def excerpt(line):
    return line if len(line) <= 1000 else line[:700] + " ...[clipped]... " + line[-280:]


def evidence(lines, source, window=None):
    events, failure_bdfs, counts = [], set(), Counter()
    unmapped_failures = ambiguous_failures = 0
    for i, line in enumerate(lines):
        kind = event_kind(line)
        if not kind:
            continue
        stamp = log_time(line) if window else None
        if stamp and not window[0] <= stamp <= window[1]:
            continue
        counts[kind] += 1
        bdfs = sorted({m.lower() for m in BDF.findall(line)})
        if kind == "enable_failure":
            failure_bdfs.update(bdfs)
            if not bdfs:
                unmapped_failures += 1
            elif len(bdfs) > 1:
                ambiguous_failures += 1
        if counts[kind] > SAMPLES_PER_KIND:
            continue
        events.append(dict(kind=kind, source=source, line=i + 1, text=excerpt(line), bdfs=bdfs,
                           window="unverified" if window and not stamp else "in_window",
                           before=[excerpt(s) for s in lines[max(i-2, 0):i]],
                           after=[excerpt(s) for s in lines[i+1:i+3]]))
    return dict(events=events, counts=dict(counts), failure_count=counts["enable_failure"],
                failure_bdfs=sorted(failure_bdfs), unmapped_failures=unmapped_failures,
                ambiguous_failures=ambiguous_failures, omitted_events=sum(counts.values()) - len(events))


def kernel_journal(since, until):
    source = "journalctl -k (current boot)"
    argv = ["journalctl", "-k", "--no-pager", "-o", "short-iso-precise", "-n", str(JOURNAL_LINES + 1),
            "--since", since, "--until", until]
    status, output, detail = command(argv, timeout=20)
    lines = [line for line in output.splitlines() if line.strip() and not line.startswith("-- ")]
    if len(lines) > JOURNAL_LINES:
        status, lines = "partial", lines[-JOURNAL_LINES:]
        detail = f"only the newest {JOURNAL_LINES} lines examined. {detail}".strip()
    elif not lines and status == "ok":
        status = "empty"
        detail = "no visible kernel records in this current-boot interval"
    return dict(source=source, argv=argv, status=status, detail=detail, lines_examined=len(lines),
                **evidence(lines, source))


def read_log(path, window):
    source = str(path)
    result = dict(source=source, status="unavailable", detail="", events=[])
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            result["detail"] = "expected a regular text log"
            return result
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            start = max(0, size - LOG_BYTES)
            if start:
                f.seek(start - 1)
                previous = f.read(1)
            data = f.read(LOG_BYTES)
            if start and previous != b"\n":
                first_end = data.find(b"\n") + 1 or len(data)
                data, start = data[first_end:], start + first_end
    except OSError as exc:
        result["detail"] = str(exc)
        return result
    if b"\0" in data[:4096]:
        result["detail"] = "binary file"
        return result
    lines = data.decode("utf-8", "replace").splitlines()
    result.update(evidence(lines, source, window))
    result.update(status="partial" if start else ("ok" if lines else "empty"),
                  detail="line numbers relative to retained tail" if start else "",
                  first_byte=start, lines_examined=len(lines))
    return result


def application_logs(paths, window):
    results, seen = [], set()
    for name in paths:
        path = Path(name)
        try:
            if not path.is_dir():
                choices = [path]
            else:
                with os.scandir(path) as entries:
                    entries_read = list(itertools.islice(entries, DIRECTORY_ENTRIES + 1))
                choices = sorted(Path(e.path) for e in entries_read[:DIRECTORY_ENTRIES]
                                 if e.is_file(follow_symlinks=False) and
                                 re.search(r"\.(?:log|txt|out|err)(?:\.\d+)?$", e.name, re.I))
                if len(entries_read) > DIRECTORY_ENTRIES or not choices:
                    results.append(dict(source=name, status="partial" if len(entries_read) > DIRECTORY_ENTRIES else "empty",
                                        detail=f"{min(len(entries_read), DIRECTORY_ENTRIES)} direct entries inspected",
                                        events=[]))
            for candidate in choices:
                if candidate in seen:
                    continue
                if len(seen) >= LOG_FILES:
                    results.append(dict(source=name, status="partial", detail=f"{LOG_FILES} file limit reached", events=[]))
                    return results
                seen.add(candidate)
                results.append(read_log(candidate, window))
        except OSError as exc:
            results.append(dict(source=name, status="unavailable", detail=str(exc), events=[]))
    return results


def optional_text(path):
    try:
        with Path(path).open("r", encoding="utf-8", errors="replace") as f:
            return f.read(4096).strip()
    except OSError:
        return None


def rdma_inventory():
    devices = []
    try:
        for dev in sorted(Path("/sys/class/infiniband").iterdir()):
            device = (dev / "device").resolve(strict=True)
            # An auxiliary RDMA device may be a child of the PCI function.
            bdf = next((p.lower() for p in reversed(device.parts) if BDF.fullmatch(p)), None)
            pf = None
            if bdf:
                physfn = Path("/sys/bus/pci/devices") / bdf / "physfn"
                if physfn.is_symlink():
                    pf = physfn.resolve(strict=True).name
            devices.append(dict(rdma=dev.name, device_path=str(device), bdf=bdf, physfn_bdf=pf,
                                firmware=optional_text(dev / "fw_ver")))
    except OSError as exc:
        return dict(status="partial" if devices else "unavailable", devices=devices, detail=str(exc))
    return dict(status="ok" if devices else "empty", devices=devices, detail="")


def inventory_command(argv):
    status, output, detail = command(argv)
    if len(output) > 32000:
        status, detail = "partial", "output clipped to 32000 characters. " + detail
    return dict(argv=argv, status=status, output=output[:32000], detail=detail)


def local_time(text):
    try:
        if not re.fullmatch(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d{1,6})?", text):
            raise ValueError
        return datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected absolute node-local YYYY-MM-DD HH:MM:SS[.ffffff]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--since", type=local_time, required=True)
    parser.add_argument("--until", type=local_time, required=True)
    parser.add_argument("--log", action="append", default=[], help="specific text log or directory of logs")
    args = parser.parse_args()
    if args.until <= args.since:
        parser.error("--until must be later than --since")
    start, end = args.since.isoformat(" "), args.until.isoformat(" ")
    inventory = dict(npu_smi_map=inventory_command(["npu-smi", "info", "-m"]),
                     hiroce5_gids=inventory_command(["hiroce5", "gids"]),
                     rdma_link=inventory_command(["rdma", "link", "show"]), rdma_devices=rdma_inventory(),
                     kernel=platform.release(), python=platform.python_version(),
                     driver_version=optional_text("/usr/local/Ascend/driver/version.info"))
    print(json.dumps(dict(host=socket.gethostname(), boot_id=optional_text("/proc/sys/kernel/random/boot_id"),
                          collected_at=datetime.now().astimezone().isoformat(), window=dict(since=start, until=end),
                          journal=kernel_journal(start, end), logs=application_logs(args.log, (args.since, args.until)),
                          inventory=inventory)))


if __name__ == "__main__":
    main()
