#!/usr/bin/env python3
"""Collect an EP32 Hyper-RoCE incident, verify L01 SHMEM initialization, or run a site recovery."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from uuid import uuid4


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STAMP = "%Y-%m-%d %H:%M:%S"
BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-1][0-9a-f]\.[0-7]")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "verify", "recover"))
    parser.add_argument("--node0", type=ipaddress.IPv4Address, default="90.90.93.84",
                        help="local UBX management IP (run here)")
    parser.add_argument("--node1", type=ipaddress.IPv4Address, default="90.90.93.188")
    parser.add_argument("--ssh-user")
    parser.add_argument("--ssh-port", type=int, default=22)
    parser.add_argument("--out", type=Path, help="new report directory on node0")
    parser.add_argument("--since", help="collect start in each host's local time, YYYY-MM-DD HH:MM:SS")
    parser.add_argument("--until", help="collect end (default now)")
    for n in (0, 1):
        parser.add_argument(f"--log{n}", action="append", default=[], metavar="PATH",
                            help=f"SHMEM or launch log file/directory on node{n}; repeatable")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--shmem-port", type=int, default=29180)
    parser.add_argument("--timeout", type=int, default=900, help="whole probe timeout, seconds")
    parser.add_argument("--peer-python", help="absolute path to node1's worker Python")
    parser.add_argument("--hook", type=Path, help="absolute path to a local platform-approved recovery executable")
    parser.add_argument("--bdf", action="append", default=[], help="allowed node0 PCI BDF; repeat for each target")
    parser.add_argument("--maintenance-drained", action="store_true", help="confirm exclusive maintenance on affected hardware")
    args = parser.parse_args(argv)
    if args.node0 == args.node1 or args.timeout < 1 or args.master_port == args.shmem_port:
        parser.error("require different nodes, distinct rendezvous/SHMEM ports and a positive timeout")
    if not all(0 < port < 65536 for port in (args.master_port, args.shmem_port, args.ssh_port)):
        parser.error("ports must be in 1..65535")
    if args.ssh_user and not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", args.ssh_user):
        parser.error("invalid SSH user")
    if args.peer_python and not Path(args.peer_python).is_absolute():
        parser.error("--peer-python must be absolute")
    if args.action == "recover":
        if not args.maintenance_drained or not args.hook or not args.hook.is_absolute() or not args.bdf:
            parser.error("recover requires --maintenance-drained --hook /approved/executable --bdf PCI_BDF")
        if not args.hook.is_file() or not os.access(args.hook, os.X_OK):
            parser.error("recovery hook must be an executable regular file")
        args.bdf = sorted({address.lower() for address in args.bdf})
        if not all(BDF.fullmatch(address) for address in args.bdf):
            parser.error("invalid PCI BDF; example: 0001:05:00.0")
    elif args.bdf or args.hook or args.maintenance_drained:
        parser.error("recovery options apply only to recover")
    if args.action != "collect" and (args.since or args.until):
        parser.error("verify/recover capture their own fresh time windows")
    try:
        end = datetime.strptime(args.until, STAMP) if args.until else datetime.now()
        start = datetime.strptime(args.since, STAMP) if args.since else end - timedelta(minutes=15)
        if start >= end:
            raise ValueError("--until must be later than --since")
        args.since, args.until = start.strftime(STAMP), end.strftime(STAMP)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def ssh_target(args):
    return (args.ssh_user + "@" if args.ssh_user else "") + str(args.node1)


def capture(args, dest, start, end):
    collector = HERE / "ubx_roce_collect.py"
    source = collector.read_bytes()

    def one(node):
        options = ["--since", start, "--until", end]
        for path in getattr(args, f"log{node}"):
            options.extend(["--log", path])
        env = os.environ.copy()
        if node:
            cmd = [shutil.which("ssh", path=os.defpath) or "ssh", "-T", "-o", "BatchMode=yes", "-o",
                   "ConnectTimeout=10", "-p", str(args.ssh_port), "--", ssh_target(args),
                   shlex.join(["python3", "-", *options])]
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("LD_PRELOAD", None)
        else:
            cmd = [sys.executable, "-", *options]
        try:
            proc = subprocess.run(cmd, input=source, capture_output=True, env=env, timeout=150)
            if proc.returncode:
                raise RuntimeError(proc.stderr.decode(errors="replace")[-4000:] or f"exit {proc.returncode}")
            report = json.loads(proc.stdout)
            if not report.get("host") or not isinstance(report.get("journal"), dict):
                raise ValueError("incomplete collector response")
        except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
            report = {"error": str(exc)}
        save(dest / f"node{node}.json", report)
        return report

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(one, (0, 1)))
    return reports


def rank_results(paths):
    complete, failures = set(), []
    for node, path in paths.items():
        if not path.is_file():
            continue
        with path.open(encoding="utf-8", errors="replace") as log:
            for line in log:
                try:
                    event = json.loads(line)
                    rank = int(event["rank"])
                    if rank not in range(node * 16, node * 16 + 16):
                        continue
                    if event["stage"] == "store_close" and event["status"] == "ok":
                        complete.add(rank)
                    if event["status"] == "failed":
                        failures.append(event)
                except (ValueError, KeyError, TypeError):
                    continue
    return sorted(complete), failures


def probe(args, dest):
    from ubx_multinode import node_script, run_stage

    env = {k: os.environ[k] for k in ("PYTHON", "UBX_CANN_SETUP") if k in os.environ}
    if not env.get("PYTHON") or not os.environ.get("UBX_CANN_LOADED"):
        raise ValueError("first source experiments/megamoe/scripts/ubx_env.sh on node0")
    env.update(DEEPEP_SHMEM_ENDPOINT=f"tcp://{args.node0}:{args.shmem_port}", DEEPEP_LL_INIT_TRACE="1")
    scripts = {}
    run_id = str(uuid4())
    for node in (0, 1):
        launch = [str(HERE / "ubx_roce_doctor.py"), "_launch", "--nnodes=2", "--nproc-per-node=16",
                  f"--node-rank={node}", f"--master-addr={args.node0}", f"--master-port={args.master_port}",
                  f"--rdzv-id={run_id}", f"--rdzv-conf=timeout={args.timeout}", "--max-restarts=0",
                  str(HERE / "ubx_roce_init_probe.py")]
        selected = dict(env, PYTHON=args.peer_python, UBX_CANN_LOADED="") if node and args.peer_python else env
        scripts[node] = node_script(REPO, selected, HERE / "ubx_env.sh", launch,
                                    peer_default=bool(node and not args.peer_python))
    logs = {n: dest / f"probe-node{n}.log" for n in (0, 1)}

    def expired(*_):
        raise TimeoutError(f"probe timed out after {args.timeout}s")

    # run_stage closes both supervised process groups even when interrupted.
    handler = signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.timeout)
    error = None
    try:
        run_stage("EP32 buffer init", scripts, logs, ssh_target=ssh_target(args), ssh_port=args.ssh_port)
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        error = str(exc)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, handler)
    complete, failures = rank_results(logs)
    return dict(passed=error is None and len(complete) == 32 and not failures,
                completed_ranks=complete, failures=failures, error=error)


def trial(args, dest):
    dest.mkdir()
    start = datetime.now().isoformat(" ", timespec="microseconds")
    result = probe(args, dest)
    end = datetime.now().isoformat(" ", timespec="microseconds")
    reports = capture(args, dest, start, end)
    save(dest / "probe.json", result)
    return result, reports


def recovery_gate(expected, result, reports):
    if result["passed"]:
        return "probe passed"
    failed_locally = any(int(row["rank"]) < 16 and row["stage"] == "buffer_init"
                         and re.fullmatch(r"aclshmemx_init_attr(?: failed)?\s*\(status\s*=\s*-4\)",
                                          row.get("error", "").strip(), re.I)
                         for row in result["failures"])
    if not failed_locally:
        return "no node0 buffer-init event with aclshmemx_init_attr status=-4"
    if any(not report.get("boot_id") for report in reports) or reports[0]["boot_id"] == reports[1]["boot_id"]:
        return "two distinct host boot IDs required"
    local, peer = (r["journal"] for r in reports)
    if peer.get("status") not in ("ok", "empty") or peer.get("failure_count", 0):
        return "peer journal unavailable, incomplete, or shows its own QP enable failure"
    if (local.get("status") != "ok" or local.get("unmapped_failures") != 0 or local.get("ambiguous_failures") != 0
            or set(local.get("failure_bdfs", [])) != set(expected)):
        return "fresh node0 kernel evidence is incomplete or the failing BDF set differs from --bdf"
    return None


def main(argv):
    args = parse(argv)
    # Enforce the local/remote orientation before touching a recovery executable.
    with socket.socket() as check:
        check.bind((str(args.node0), 0))
    if args.out:
        dest = args.out.resolve()
        dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    else:
        dest = Path(tempfile.mkdtemp(prefix="ubx-roce-", dir=Path.cwd()))
    print(f"Report directory: {dest}", flush=True)
    summary = dict(action=args.action, node0=str(args.node0), node1=str(args.node1), status="interrupted")
    try:
        if args.action == "collect":
            reports = capture(args, dest, args.since, args.until)
            summary["journal"] = [r.get("journal", {}).get("status", "unavailable") for r in reports]
            summary["failure_bdfs"] = [r.get("journal", {}).get("failure_bdfs", []) for r in reports]
            summary["kernel_qp_enable_failures"] = [r.get("journal", {}).get("failure_count") for r in reports]
            summary["incomplete_log_inputs"] = [row["source"] for r in reports for row in r.get("logs", [])
                                                if row["status"] != "ok"]
            complete = all(s in ("ok", "empty") for s in summary["journal"]) and not summary["incomplete_log_inputs"]
            summary["status"] = "collected" if complete else "partial"
            return 0 if summary["status"] == "collected" else 2
        result, reports = trial(args, dest / "before")
        summary["completed_ranks_before"] = len(result["completed_ranks"])
        summary["failure_bdfs_before"] = [r.get("journal", {}).get("failure_bdfs", []) for r in reports]
        if result["passed"] or args.action == "verify":
            summary["status"] = "init_passed" if result["passed"] else "init_failed"
            return 0 if result["passed"] else 1
        reason = recovery_gate(args.bdf, result, reports)
        if reason:
            summary.update(status="recovery_skipped", reason=reason)
            return 2
        summary.update(status="recovery_started", hook=str(args.hook), bdfs=args.bdf)
        save(dest / "summary.json", summary)
        with (dest / "recovery.log").open("w") as log:
            action = subprocess.run([str(args.hook), *args.bdf], stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, check=False)
        if action.returncode:
            summary.update(status="recovery_command_failed", returncode=action.returncode)
            return 1
        result, reports = trial(args, dest / "after")
        summary["completed_ranks_after"] = len(result["completed_ranks"])
        summary["failure_bdfs_after"] = [r.get("journal", {}).get("failure_bdfs", []) for r in reports]
        summary["status"] = "init_recovered" if result["passed"] else "init_still_failing"
        return 0 if result["passed"] else 1
    except (OSError, ValueError, RuntimeError) as exc:
        summary.update(status="error", reason=str(exc))
        return 2
    finally:
        save(dest / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    if sys.argv[1:2] == ["_launch"]:
        from run_megamoe import ubx_wheel_env
        env = ubx_wheel_env(os.environ)
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        os.execve(sys.executable, [sys.executable, "-P", "-m", "torch.distributed.run", *sys.argv[2:]], env)
    try:
        sys.exit(main(sys.argv[1:]))
    except OSError as exc:
        sys.exit(f"UBX doctor: {exc}")
