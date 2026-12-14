"""Recompute rank maxima, A/B comparisons and follow-up choices without torch or a device."""

from collections import Counter, defaultdict
import csv
from decimal import Decimal
import json
from statistics import mean, quantiles, correlation, StatisticsError


def save_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def compare(row, base):
    if not base or any(row[k] != base[k] for k in ("routes", "logical_bytes", "scope")):
        return None
    return 100 * (row["GBps"] / base["GBps"] - 1)


def aggregate(job, op, records, raw=None):
    field = "fused_combine" if job["api"] == "v1" and op.startswith("combine") else "comm"
    label = dict(batch=job["batch"], tag=job["tag"], case=job["case"], op=op)
    ranks = []
    plans = set()
    for rank, entry in enumerate(records):
        if entry["rank"] != rank:
            raise ValueError("rank identity mismatch")
        result = entry["operators"][op]
        plans.add(tuple(result["native"]["plan"]))
        samples = defaultdict(dict)
        for k in result["profile"]["kernels"]:
            if k["stage"] in (field, "notify", "reduce", "permute", "layout"):
                sample = samples[k["sample"]]
                if k["stage"] in sample:
                    raise ValueError("duplicated stage")
                sample[k["stage"]] = k
        if sorted(samples) != list(range(30)):
            raise ValueError("incomplete samples")
        data = []
        for i in range(30):
            s = samples[i]
            n, c = s["notify"], s[field]
            notify = 32 if job["api"] == "v2" and op.startswith("dispatch") else job["aiv"]
            if int(n["block_num"]) != notify or int(c["block_num"]) != job["aiv"]:
                raise ValueError("unexpected core count")
            if op.startswith("combine") and (
                n["name"] != "cached_notify_combine_kernel" or (field == "comm" and int(s["reduce"]["block_num"]) != 48)
            ):
                raise ValueError("combine notify or reduce mismatch")
            gap = Decimal(c["start_us"]) - Decimal(n["start_us"]) - Decimal(n["duration_us"])
            row = dict(
                **label,
                rank=rank,
                device=entry["device"],
                sample=i,
                scope=field,
                gap_us=float(gap),
                notify_start=n["start_us"],
                timed_start=c["start_us"],
                time_us=float(c["duration_us"]),
                **{
                    stage + "_us": float(s.get(stage, {}).get("duration_us", 0))
                    for stage in ("layout", "permute", "notify", "reduce")
                },
            )
            data.append(row)
            if raw is not None:
                raw.append(row)
        ranks.append(data)
    if len(records) != job["ep"] or len(plans) != 1 or len({r["workspace"] for r in records}) != 1:
        raise ValueError("incomplete or inconsistent rank group")
    plan = plans.pop()

    def slowest(key):
        return [max(group, key=lambda x: x[key]) for group in zip(*ranks)]

    def maxima(key):
        return [s[key] for s in slowest(key)]

    def mode(key, what):
        return Counter(s[what] for s in slowest(key)).most_common(1)[0][0]

    times = maxima("time_us")
    gaps = maxima("gap_us")
    windows = [mean(times[i : i + 10]) for i in (0, 10, 20)]
    size = mean(r["operators"][op]["logical"] for r in records)
    try:
        corr = correlation(gaps, times)
    except StatisticsError:
        corr = ""

    def split(long):
        values = [t for t, g in zip(times, gaps) if (g > 10) == long]
        return mean(values) if values else ""

    def percentiles(key, values):
        if not any(values):
            return {key + "_" + stat + "_us": None for stat in ("mean", "p50", "p95")}
        cuts = quantiles(values, n=100, method="inclusive")
        return {key + "_mean_us": mean(values), key + "_p50_us": cuts[49], key + "_p95_us": cuts[94]}

    return dict(
        **label,
        scope=field,
        GBps=size / mean(times) / 1000,
        logical_bytes=size,
        workspace=records[0]["workspace"],
        policy="P%d/W%d/Q%d/v%d" % tuple(plan[3:7]),
        self_copy=plan[7],
        weight_mode=plan[8],
        native=json.dumps(records[0]["operators"][op]["native"]),
        **percentiles("timed", times),
        **percentiles("notify", maxima("notify_us")),
        **percentiles("reduce", maxima("reduce_us")),
        layout_us=mean(maxima("layout_us")) or None,
        permute_us=mean(maxima("permute_us")) or None,
        w1_us=windows[0],
        w2_us=windows[1],
        w3_us=windows[2],
        window_pct=100 * (max(windows) / min(windows) - 1),
        mean_max_gap_us=mean(gaps),
        gap_corr=corr,
        gap_gt10_count=sum(t > 10 for t in gaps),
        mean_us_gap_gt10=split(True),
        mean_us_gap_le10=split(False),
        gap_rank=mode("gap_us", "rank"),
        gap_device=mode("gap_us", "device"),
        slow_rank=mode("time_us", "rank"),
        slow_device=mode("time_us", "device"),
        routes="|".join(r["route"] for r in records),
    )


def read_results(out, jobs, raw=None):
    results = []
    for job in jobs:
        key = job["tag"] + "__" + job["case"]
        root = out / job["batch"]
        marker = root / (key + ".json")
        if not marker.exists():
            continue
        meta = json.loads(marker.read_text())
        if meta["job"] != json.loads(json.dumps(job)):
            raise ValueError(f"changed job: {key}")
        folder = root / meta["attempt"]
        records = [json.loads((folder / f"rank{i}" / key / "result.json").read_text()) for i in range(job["ep"])]
        results.extend(aggregate(job, op, records, raw) for op in job["ops"])
    return results


def history(prior):
    def read(prefix):
        path = prior / f"{prefix}-comparison.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            return {(r["case"], r["op"]): r for r in csv.DictReader(f)}

    return read("summary"), read("retest")


def write_report(out, prior, jobs):
    initial, retest = history(prior)
    raw = []
    rows = read_results(out, jobs, raw)
    by_key = defaultdict(dict)
    for r in rows:
        by_key[r["case"], r["op"]][r["tag"]] = r
    missing = [f"{j['tag']} {j['case']} {op}" for j in jobs for op in j["ops"] if j["tag"] not in by_key[j["case"], op]]
    for r in rows:
        k = r["case"], r["op"]
        refs = by_key[k]
        if "B" in refs and compare(r, refs["B"]) is None:
            missing.append(f"{k} {r['tag']}: route, byte count or kernel scope differs from B")
        for tag in ("B", "B180", "S", "N", "K", "M", "Xoff"):
            r["vs_" + tag + "_pct"] = compare(r, refs.get(tag))
        for label, old in (("initial", initial.get(k)), ("retest", retest.get(k))):
            for version in ("A", "B"):
                value = float(old[version + "_GBps_per_rank"]) if old else None
                r[label + "_" + version] = value
                if old and float(old[version + "_logical_bytes_per_rank"]) != r["logical_bytes"]:
                    raise ValueError(f"historical numerator mismatch {k}")
                r[f"vs_{label}_{version}_pct"] = 100 * (r["GBps"] / value - 1) if value else None
    save_csv(out / "timing.csv", rows)
    save_csv(out / "samples.csv", raw)
    issues = []
    for k, old in retest.items():
        if float(old["change_pct"]) >= -3 or float(initial[k]["change_pct"]) >= -3:
            continue
        refs = by_key[k]
        base = refs.get("B")
        if not base:
            missing.append("B " + " ".join(k))
            continue
        matches = [r for r in refs.values() if r["vs_B_pct"] is not None and r["tag"] not in ("Rot", "K", "M", "B180")]
        best = max(matches, key=lambda r: r["GBps"])
        suffix = "fused_combine" if best["scope"] == "fused_combine" else "comm"
        tail = min(float(t[k][f"A_{suffix}_us_p95"]) for t in (initial, retest))
        issues.append(
            dict(
                case=k[0],
                op=k[1],
                scope=best["scope"],
                historical_A=base["initial_A"],
                retest_A=base["retest_A"],
                retest_B=base["retest_B"],
                B=base["GBps"],
                best_observed=best["tag"],
                best_GBps=best["GBps"],
                vs_B_pct=best["vs_B_pct"],
                vs_initial_A_pct=best["vs_initial_A_pct"],
                vs_retest_A_pct=best["vs_retest_A_pct"],
                p95_us=best["timed_p95_us"],
                window_pct=best["window_pct"],
                status="below_history"
                if min(best["vs_initial_A_pct"], best["vs_retest_A_pct"]) < -3
                else "check_variance"
                if best["window_pct"] > 3 or best["timed_p95_us"] > tail * 1.03
                else "within_3pct",
                **{
                    tag + "_vs_B_pct": r.get("vs_B_pct") if r else None
                    for tag, r in ((t, refs.get(t)) for t in ("S", "N", "M", "K", "Rot", "Xon", "B180", "L"))
                },
            )
        )
    save_csv(out / "regressions.csv", issues)
    for r in issues:
        print(
            f"{r['case']} {r['op']}  A(retest)={r['retest_A']:.2f} B={r['B']:.2f} "
            f"best={r['best_observed']} {r['best_GBps']:.2f} GB/s/rank  {r['status']}"
        )
    (out / "missing.txt").write_text("\n".join(missing))
    print(f"{len(rows)} measurements, {len(issues)} historical regressions, {len(missing)} missing in {out}")
    if missing:
        raise SystemExit(2)
