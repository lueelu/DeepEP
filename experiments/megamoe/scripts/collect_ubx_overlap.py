# Copyright (c) 2026, Lu Lu
"""Compute EP32 first-window overlap on node0 using completed perf runs on two disks."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


ARMS = ("gelu", "swiglu")
PERF_DIRS = {"perf-w8a8": "fp8xfp8", "perf-w4a8": "fp8xfp4"}


def perf_directory(run):
    matches = [name for name in PERF_DIRS if all(
        (run / arm / name / "rank_0" / "manifest.json").is_file() for arm in ARMS)]
    if len(matches) != 1:
        raise ValueError(f"{run}: expected one matching GELU/SwiGLU perf-w8a8 or perf-w4a8 run, found {matches}")
    return matches[0]


def link_local(src, dst):
    dst.symlink_to(src, target_is_directory=True)


def fetch_peer(peer, peer_dir, destination, port):
    # Protect remote path arguments and keep the system SSH client off the CANN library path.
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    ssh = shutil.which("ssh", path=os.defpath) or "ssh"
    shell = shlex.join([ssh, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                        "-o", "ServerAliveCountMax=3", "-p", str(port)])
    includes = ["/rank_1[6-9]/", "/rank_2[0-9]/", "/rank_3[01]/", "/rank_*/manifest.json", "/rank_*/bs_*/"]
    includes += [f"/rank_*/bs_*/{name}" for name in
                 ("profiling.json", "resources.json", "roce_timer.json", "roce_timer.bin", "roce_trace.json")]
    cmd = ["rsync", "-rzS", "--protect-args", "-e", shell, *(f"--include={rule}" for rule in includes),
           "--exclude=*", "--", f"{peer}:{peer_dir}/", str(destination) + "/"]
    print(f"Reading {peer}:{peer_dir} (ranks 16–31)", flush=True)
    subprocess.run(cmd, check=True, env=env)


def collect(run, peer, remote, port):
    if __package__:
        from .compare_ubx_native_overlap import compare
    else:
        # The quickstart invokes this script using the installed wheel's isolated Python.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from compare_ubx_native_overlap import compare
        finally:
            sys.path.pop(0)

    perf = perf_directory(run)
    output = run / "native-overlap.json"
    # A private, fresh view prevents a failed transfer or an old rank tree from contaminating a rerun.
    with tempfile.TemporaryDirectory(dir=run, prefix=".collect-overlap-") as tmp:
        work = Path(tmp)
        for arm in ARMS:
            local = run / arm / perf
            manifest = json.loads((local / "rank_0" / "manifest.json").read_text(encoding="utf-8"))
            if (manifest["ep_size"] != 32 or manifest["backend"] != "mte_roce"
                    or manifest["config"]["model"]["mma_type"] != PERF_DIRS[perf]):
                raise ValueError(f"{local}: expected EP32 mte_roce and {PERF_DIRS[perf]}")
            view = work / arm
            view.mkdir()
            local_dirs = [local / f"rank_{rank}" for rank in range(16)]
            for directory in local_dirs:
                if not (directory / "manifest.json").is_file():
                    raise ValueError(f"node0 missing {directory}/manifest.json")
            origin = remote / arm / perf
            fetch_peer(peer, origin, view, port)
            missing = [r for r in range(16, 32) if not (view / f"rank_{r}/manifest.json").is_file()]
            if missing:
                raise ValueError(f"{peer}:{origin}: missing rank manifests {missing}")
            for directory in local_dirs:
                link_local(directory, view / directory.name)

        report = compare(work / "gelu", work / "swiglu")
        for arm in ARMS:
            # Persist actual evidence locations, not paths into the temporary view.
            report["arms"][arm].update(root=str(run / arm / perf), peer_root=f"{peer}:{remote / arm / perf}")
        staged = work / output.name
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(staged, output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="completed run directory on node0 (contains gelu/ and swiglu/)")
    parser.add_argument("--peer", default="90.90.93.188", help="node1 SSH host or user@host")
    parser.add_argument("--peer-run-dir", type=PurePosixPath, help="node1 run directory (default: same absolute path)")
    parser.add_argument("--ssh-port", type=int, default=22)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"(?:[\w][\w.-]*@)?[\w][\w.-]*", args.peer, re.ASCII) or not 1 <= args.ssh_port <= 65535:
        parser.error("expected a valid SSH host and port")
    run = args.run_dir.resolve()
    remote = args.peer_run_dir or PurePosixPath(run.as_posix())
    if args.peer_run_dir and not remote.is_absolute():
        parser.error("--peer-run-dir must be an absolute path on node1")
    try:
        report = collect(run, args.peer, remote, args.ssh_port)
    except (OSError, ValueError, TypeError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print("First-window overlap       GELU     SwiGLU     A-B (pp)")
    for phase, delta in report["gelu_minus_swiglu_pp"].items():
        gelu, swiglu = (report["arms"][arm]["phases"][phase]["overlap_rate"] for arm in ARMS)
        print(f"{phase:20s} {gelu:9.2%} {swiglu:9.2%} {delta:+10.2f}")
    print("Report:", run / "native-overlap.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
