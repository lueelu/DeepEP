"""Single-node BF16 rank scheduling recheck on eight Ascend950 devices.

Run with the original CANN environment and --prior PREVIOUS_RUN. This reads the
two comparison CSVs, verified baseline wheel and SHMEM SDK from PREVIOUS_RUN.
Each build runs from a private installation. Reuse --out to resume captures.
--plan-only and --report-only require neither torch nor a device.

    python benchmarks/clos/bench_rank_recheck.py --prior /path/to/previous/run

The previous A results are read only. B is the pinned candidate, M and K
are its parents. B180 controls the workspace size and Rot rotates EP4 ranks.
S removes SIMT reporting, N also removes the AIV diagnostics, L isolates the
two metadata reports. Xoff/Xon controls the 10-AIV local copy assignment.
All diagnostics are built in temporary source copies. PLANS below holds the
runtime dispatch and combine overrides. Only compare matching timing scopes.

After the run, check missing.txt, then regressions.csv (best observed per
historical regression), timing.csv (all variants) and samples.csv (per rank).
Results against A are cross-run comparisons. A diagnostic win is not a
production performance guarantee.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from collections import defaultdict

from rank_recheck_report import compare, history, read_results, save_csv, write_report

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = "895cb72730cb728674757813324d5525d495bc0d"
REVISIONS = {"K": "69664fc86002eb51ffafb7618d029dbf0b27b509", "M": "48506f9dd26dcf83bdaca3ae1ffc296d877d3c0e"}
OPS = dict(
    f="dispatch",
    u="dispatch-unweighted",
    c="cached-dispatch",
    w="cached-dispatch-weighted",
    a="combine_unweighted",
    b="combine_weighted",
)
# Per-op overrides are applied after the default QP reservation. Zero weight mode means auto.
PLANS = {
    "D112": (1, 1, 2, 32),
    "D111": (1, 1, 1, 32),
    "C8old": (2, 2, 1, 32),
    "C32old": (1, 2, 1, 32),
    "Cudma": (1, 1, 1, 32, 1),
    "W1v8": (1, 1, 1, 8),
    "W2v8": (1, 2, 1, 8),
    "W2v32": (1, 2, 1, 32),
}


def matrix():
    # Only group launches with the same build, capacity, device mapping, EP and API.
    jobs = []

    def add(tag, hidden, cores, ops, *, ep=8, api="v2", expand=0):
        build = "X" if tag in ("Xon", "Xoff") else "B" if tag in PLANS or tag in ("Rot", "B180") else tag
        batch = f"{tag if tag in ('Rot', 'B180') else build}-{api}-ep{ep}"
        case = f"{api}-ep{ep}-bf16-x{expand}-h{hidden}-c{cores}"
        jobs.append(
            dict(
                batch=batch,
                build=build,
                tag=tag,
                case=case,
                api=api,
                ep=ep,
                hidden=hidden,
                aiv=cores,
                expand=expand,
                ops=[OPS[k] for k in ops],
                plan=PLANS.get(tag, ()),
            )
        )

    for tag in ("B", "M", "S", "N", "K"):
        full = tag in ("B", "N")
        add(tag, 2816, 8, "fucw")
        add(tag, 1536, 8, "fucw", expand=1)
        if tag not in ("K", "M"):
            add(tag, 2816, 8, "fucw", expand=1)
            add(tag, 2176, 8, "fucw")
            add(tag, 2176, 32, "w")
            add(tag, 1536, 8, "fucw" if tag == "B" else "fw")
            for cores in (10, 12):
                add(tag, 1536, cores, "fucw")
                if tag == "B":
                    for candidate in ("D112", "D111"):
                        add(candidate, 1536, cores, "fucw")
            if full:
                add(tag, 1024, 32, "a")
            if tag == "B":
                for h in (1024, 1536, 2048):
                    if h != 1024:
                        add("B", h, 32, "a")
                    else:
                        add("W1v8", h, 32, "a")
                    add("W2v8", h, 32, "a")
                    add("W2v32", h, 32, "a")
        add(tag, 1536, 32, "fucw", ep=4)
        if full:
            add(tag, 1536, 8, "a", ep=4)
        add(tag, 1536, 8, "fcab" if tag == "B" else "fcb" if full else "fc", api="v1")
        if full:
            add(tag, 1536, 32, "ab" if tag == "B" else "a", api="v1")
        if tag == "B":
            add("Cudma", 1536, 8, "b", api="v1")
            add("C8old", 1536, 8, "ab", api="v1")
            add("C32old", 1536, 32, "ab", api="v1")
            add("Rot", 1536, 8, "a", ep=4)
            add("Rot", 1536, 32, "fucw", ep=4)
            add("B180", 2816, 8, "fucw")
    for tag in ("Xoff", "Xon"):
        add(tag, 1536, 10, "fucw")
    for h in (2176, 2816):
        add("L", h, 8, "fucw")
    return jobs


def patch_copy(src, build):
    """Diagnostic builds only. Never edit the checkout, remove a check, or bypass a trap."""
    if build in ("S", "N"):
        p = src / "csrc/direct/kernels/dispatch/dispatch_diagnostics.h"
        key = "#define DEEPEP_DISPATCH_SIMT_TRAP"
        head, marker, body = p.read_text().partition(key)
        if not marker or not body.rstrip().endswith("while (0)"):
            raise ValueError("unexpected SIMT macro")
        p.write_text(head + key + "(fmt, ...) do { __asc_simt_vf::__trap(); } while (0)\n")
    if build == "N":
        count = 0
        kernels = src / "csrc/direct/kernels"
        for p in [kernels / "common/udma_shared_sender.h", *(kernels / "dispatch").glob("*.h")]:
            text, n = re.subn(r'(?ms)^ +AscendC::printf\("\[(?:CLOS_DISPATCH|DEEPEP_UDMA)\].*?\);\n', "", p.read_text())
            if n:
                p.write_text(text)
                count += n
        if count != 21:
            raise ValueError(f"unexpected AIV diagnostic count {count}")
    if build == "L":
        p = src / "csrc/direct/kernels/dispatch/channel_metadata.h"
        text, n = re.subn(
            r'DEEPEP_DISPATCH_SIMT_TRAP\("stage=(?:plan_metadata|remote_metadata) .*?\);',
            "__asc_simt_vf::__trap();",
            p.read_text(),
            flags=re.S,
        )
        if n != 2:
            raise ValueError("unexpected metadata trap count")
        p.write_text(text)
    if build == "X":
        p = src / "csrc/direct/ops/dispatch.cpp"
        key = "    LastDispatchOverlapOptions() = tiling.dispatch_self_after_submit"
        text = p.read_text()
        if text.count(key) != 1:
            raise ValueError("unexpected host dispatch tiling")
        p.write_text(
            text.replace(
                key,
                """    // Diagnostic only. Give the two spare AIVs the local copy on this test shape.
    if (peer_dispatch && world_size == 8 && resolved_num_aiv == 10 && metadata_first == 8 &&
        !launch_plan.empty() && !x_scales.has_value() && enabled_option("DEEPEP_CLOS_DIAG_TEN_HELPERS", false)) {
        tiling.dispatch_self_after_submit = 0;
    }
"""
                + key,
            )
        )


def run(cmd, log, *, cwd, env=None):
    print(f"{shlex.join(map(str, cmd))}  > {log}", flush=True)
    with log.open("a") as f:
        subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def site_for(args, build):
    cache = args.out / "builds" / build
    cache.mkdir(parents=True, exist_ok=True)
    marker = cache / "build.json"
    if marker.exists():
        prev = json.loads(marker.read_text())
        if all((cache / "site" / f).is_file() and sha(cache / "site" / f) == h for f, h in prev["installed"].items()):
            return cache / "site"
        raise RuntimeError(f"cached build changed: {cache}")
    revision = REVISIONS.get(build, BASE)
    wheel = None
    inventory = args.prior / "inventory/artifacts.json"
    if build == "B" and inventory.is_file():
        prior = json.loads(inventory.read_text())["B"]
        candidate = args.prior / "wheels" / "B" / Path(prior["wheel"]).name
        if (
            prior["commit"] == BASE
            and not prior["git_status"]
            and candidate.is_file()
            and sha(candidate) == prior["wheel_sha256"]
        ):
            wheel = candidate
    for value in args.reuse:
        tag, digest, directory = value.split(":", 2)
        if tag == build and tag in ("B", "M", "K"):
            wheel = next((p for p in Path(directory).glob("*.whl") if sha(p) == digest), None)
    log = cache / "build.log"
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        src = Path(temp)
        if wheel is None:
            run(["git", "archive", "--format=tar", "-o", src / "sources.tar", revision], log, cwd=REPO)
            run(["tar", "-xf", "sources.tar"], log, cwd=src)
            (src / "sources.tar").unlink()
            patch_copy(src, build)
            run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "wheel",
                    "--no-deps",
                    "--no-build-isolation",
                    "--no-cache-dir",
                    "-v",
                    ".",
                    "-w",
                    src / "dist",
                ],
                log,
                cwd=src,
            )
            (wheel,) = list((src / "dist").glob("*.whl"))
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-compile",
                "--no-deps",
                "--target",
                src / "site",
                wheel.resolve(),
            ],
            log,
            cwd=cache,
        )
        site = src / "site"
        installed = {str(p.relative_to(site)): sha(p) for p in site.rglob("*") if p.is_file() and p.suffix != ".pyc"}
        if not any(p.endswith("libdeepep_clos_kernels.so") for p in installed):
            raise ValueError("wheel has no Clos kernels")
        if installed.get("deep_ep/.libs/libshmem.so") != sha(Path(os.environ["SHMEM_ROOT"]) / "lib/libshmem.so"):
            raise ValueError("wheel and reference SDK have different SHMEM libraries")
        site.rename(cache / "site")
        marker.write_text(
            json.dumps(dict(build=build, revision=revision, wheel=sha(wheel), installed=installed), indent=2)
        )
    return cache / "site"


def schedule(jobs):
    batches = defaultdict(list)
    for j in jobs:
        batches[j["batch"]].append(j)
    return batches


def execute(args, jobs):
    from bench_v2_bandwidth import check_idle
    import fcntl

    with (args.out / "running.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sdk = Path(os.environ.get("SHMEM_ROOT", args.prior / "B/third-party/shmem/install/shmem")).resolve()
        run(
            [sys.executable, REPO / "scripts/record_shmem_sdk.py", "--sdk", sdk, "--check"],
            args.out / "sdk.log",
            cwd=REPO,
        )
        sdk_info = json.loads((sdk / "deepep-sdk.json").read_text())
        if sdk_info["revision"] != json.loads((REPO / "dependencies.lock.json").read_text())["shmem"]["revision"]:
            raise ValueError("SHMEM revision mismatch")
        for k in list(os.environ):
            if k.startswith("DEEPEP_CLOS_"):
                del os.environ[k]
        if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
            raise ValueError("Use the original device mapping and asynchronous launch environment")
        os.environ.update(SHMEM_ROOT=str(sdk), DEEPEP_BUILD_TYPE="Release", PYTHONUNBUFFERED="1")
        for revision in (BASE, *REVISIONS.values()):
            subprocess.run(["git", "cat-file", "-e", revision + "^{commit}"], cwd=REPO, check=True)
        stamp = args.out / "run.json"
        parameters = dict(
            sdk=sdk_info,
            python=sys.version,
            bench={p.name: sha(p) for p in HERE.glob("*.py")},
            history=[sha(args.prior / f"{prefix}-comparison.csv") for prefix in ("summary", "retest")],
            golden=sha(REPO / "tests/clos/common.py"),
            devices=8,
        )
        if stamp.exists() and json.loads(stamp.read_text()) != parameters:
            raise ValueError("configuration changed; choose another --out")
        stamp.write_text(json.dumps(parameters, indent=2))
        failed_builds = set()
        failed_batches = set()

        def launch(batch, group):
            root = args.out / batch
            root.mkdir(exist_ok=True)
            remaining = [j for j in group if not (root / (j["tag"] + "__" + j["case"] + ".json")).exists()]
            if not remaining:
                return
            first = group[0]
            build, ep = first["build"], first["ep"]
            if build in failed_builds:
                return
            attempt = Path(tempfile.mkdtemp(dir=root, prefix="attempt-"))
            print(
                f"BEGIN {batch}: {len(remaining)} captures, {sum(len(j['ops']) for j in remaining)} measurements",
                flush=True,
            )
            try:
                site = site_for(args, build)
            except Exception:
                failed_builds.add(build)
                raise
            smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
            (attempt / "devices.txt").write_text(smi)
            check_idle(smi, 0, ep)
            path = attempt / "jobs.json"
            path.write_text(json.dumps(remaining))
            env = dict(os.environ, PYTHONPATH=str(site), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--max-restarts=0",
                "--monitor-interval=1",
                f"--nproc-per-node={ep}",
                HERE / "rank_recheck_worker.py",
                path,
            ]
            run(cmd, attempt / "worker.log", cwd=attempt, env=env)
            (attempt / "completed").touch()
            # Publish the last capture only after all workers exit successfully.
            for p in attempt.glob("*__*.json"):
                p.replace(root / p.name)
            print(f"DONE {batch}", flush=True)

        def run_batches(todo):
            for name, group in schedule(todo).items():
                try:
                    launch(name, group)
                except Exception as exc:
                    failed_batches.add(name)
                    print("FAILED", name, exc, flush=True)
                    with (args.out / "failures.log").open("a") as f:
                        print(time.ctime(), name, exc, file=f)

        required = [j for j in jobs if j["build"] != "L"]
        run_batches(required)
        # Retry partial captures once after the independent batches, never rebuild in a loop.
        if failed_batches:
            run_batches([j for j in required if j["batch"] in failed_batches and j["build"] not in failed_builds])
        extra = followups(jobs, read_results(args.out, jobs))
        if extra:
            run_batches(extra)
        return required + extra


def followups(jobs, results):
    # Reuse built libraries. Combine changes only if both independently improve the same operation.
    by_key = defaultdict(dict)
    for r in results:
        by_key[r["case"], r["op"]][r["tag"]] = r
    extra = []
    metadata = False
    for job in jobs:
        if job["tag"] != "B":
            continue
        for op in job["ops"]:
            rows = by_key[job["case"], op]
            if "B" not in rows:
                continue
            gains = {tag: compare(r, rows["B"]) for tag, r in rows.items()}
            if job["hidden"] in (2176, 2816) and job["aiv"] == 8 and not job["expand"]:
                metadata |= abs(gains.get("S") or 0) >= 2

            def best(tags):
                return max((t for t in tags if (gains.get(t) or 0) >= 3), key=gains.get, default=None)

            variant, plan = best(("S", "N")), best(PLANS)
            if variant and plan:
                tag = variant + "+" + plan
                shared = next((x for x in extra if x["case"] == job["case"] and x["tag"] == tag), None)
                if shared:
                    shared["ops"].append(op)
                else:
                    extra.append(
                        dict(
                            job,
                            batch="joint-" + variant + job["batch"][1:],
                            tag=tag,
                            build=variant,
                            plan=PLANS[plan],
                            ops=[op],
                        )
                    )
    if metadata:
        extra.extend(j for j in jobs if j["build"] == "L")
    return extra


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--prior", type=Path, required=True, help="Existing run with summary-comparison.csv and retest-comparison.csv"
    )
    p.add_argument("--out", type=Path, help="Use the same directory to resume completed captures")
    p.add_argument(
        "--reuse", action="append", default=[], metavar="TAG:SHA256:WHEEL_DIR", help="Reuse a verified B, M or K wheel"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    args.prior = args.prior.resolve()
    args.out = (args.out or args.prior / "rank-recheck").resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = matrix()

    def manifest():
        save_csv(args.out / "matrix.csv", [dict(j, ops=",".join(j["ops"])) for j in jobs])

    manifest()
    for name, group in schedule(jobs).items():
        print(name, len(group), "captures", sum(len(j["ops"]) for j in group), "measurements")
    if not args.plan_only:
        initial, retest = history(args.prior)
        wanted = {(j["case"], op) for j in jobs if j["tag"] == "B" for op in j["ops"]}
        if not wanted.issubset(initial) or not retest:
            p.error("--prior needs the original single-node comparisons")
        if args.report_only:
            jobs = [j for j in jobs if j["build"] != "L"] + followups(jobs, read_results(args.out, jobs))
        else:
            jobs = execute(args, jobs)
        manifest()
        write_report(args.out, args.prior, jobs)


if __name__ == "__main__":
    main()
