"""Compare eager and captured MegaMoE on two 16-rank hosts, using the same physical routes."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from deep_ep_experimental.megamoe import (
    StoreGroup, SymmBuffer, fp8_fp4_mega_moe, golden, prepare_weights_for_mega_moe,
)
from deep_ep_experimental.megamoe.api import _extension
from deep_ep_experimental.megamoe.benchmark import inputs, load_config
from deep_ep_experimental.megamoe.performance import DEFAULT_ALIGNMENT, collect_profile, summarize_rounds
from deep_ep_experimental.megamoe.reference import error_metrics, make_weights, quantize_input

WORLD, STEPS = 32, 160
BF16_DECODE_BATCHES = (24, 48, 96, 120, 144)
TAIL = (159, 0, 80, 1, 158, 2, 79, 3)


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()


def input_at(folder, config, kind, rank, step, bs):
    if folder:
        fields = ("bf16", "ids", "coeff") if kind == "bf16" else ("x", "scale", "ids", "coeff")
        with np.load(folder / f"input_{step}.npz") as data:
            return tuple(data[k] for k in fields)
    sample = dict(config, seed=config["seed"] + 65537 * step)
    x, ids, coeff = inputs(sample, rank, bs, "balanced", world=WORLD)
    ids = (ids + step) % config["model"]["num_experts"]
    if kind == "bf16":
        return (x.view(np.uint32) >> 16).astype(np.uint16), ids, coeff
    return (*quantize_input(x), ids, coeff)


def weights(folder, config, rank, role, torch, *, tiled=False):
    model = config["model"]
    shared = role == "shared"
    n = model["num_shared_experts"] if shared else model["num_experts"] // WORLD
    if folder:
        pairs = []
        for j in range(2):
            with np.load(folder / f"{role}{j}.npz") as data:
                pairs.append((data["w"], data["sf"]))
    else:
        pairs = make_weights(n, model["hidden"], model["intermediate_hidden"],
                             config["seed"] + (100000 if shared else rank), native_fp8=shared)
    hashes, groups = [], []
    for w, sf in pairs:
        hashes.append(digest((w, sf)))
        dtype = torch.float8_e4m3fn if shared else torch.uint8
        groups.append(([torch.from_numpy(wi).npu().view(dtype) for wi in w],
                       [torch.from_numpy(si).npu().view(torch.float8_e8m0fnu) for si in sf]))
    options = {"use_routed_n256": True} if tiled else {}
    owner = prepare_weights_for_mega_moe(*groups, shared=shared, **options)
    return owner, hashes


def profile(torch, case, dest, bs):
    cfg = dict(iters=30, alignment=DEFAULT_ALIGNMENT)
    prefix = torch.zeros((DEFAULT_ALIGNMENT["rows"], DEFAULT_ALIGNMENT["cols"]), device="npu", dtype=torch.float32)
    torch.exp(prefix, out=prefix)
    flush = torch.zeros(256 * 1024**2 // 4, device="npu", dtype=torch.int32)
    total = torch.empty((), device="npu", dtype=torch.int32)
    torch.sum(flush, dim=(0,), dtype=torch.int32, out=total)
    samples = collect_profile(lambda _: case.forward(bs, stats=False), case.group, torch, cfg, prefix, dest / "profiler", bs,
                              method="legacy-read", flush_buffer=flush, sum_out=total)
    rows = case.group.all_gather([s["duration_us"] for s in samples], "fixed device times")
    if case.group.rank() == 0:
        report = summarize_rounds(rows, 16)
        (dest.parent / "fixed_perf.json").write_text(json.dumps(dict(
            rank0_mean_us=report["rank0_mean_us"], rank_max_mean_us=report["rank_max_mean_us"], all_32x30_us=rows)))


class DeviceCase:
    def __init__(self, buffer, config, kind, group, routed, shared):
        import torch

        self.buf, self.config, self.kind, self.group = buffer, config, kind, group
        self.routed, self.shared = routed, shared
        self.y = torch.empty_like(buffer.x, dtype=torch.bfloat16)
        self.x = torch.empty_like(self.y) if kind == "bf16" else None
        self.counts = torch.empty(buffer.num_experts // WORLD, device=self.y.device, dtype=torch.int32)

    def install(self, bs, step, folder=None, target=None):
        import torch

        buf = self.buf if target is None else target
        sample = input_at(folder, self.config, self.kind, self.group.rank(), step, bs)
        *features, ids, coeff = map(torch.from_numpy, sample)
        if self.x is None:
            buf.x[:bs].copy_(features[0].view(torch.float8_e4m3fn))
            buf.x_sf[:bs].view(torch.uint8).reshape(-1).copy_(features[1].view(torch.uint8).reshape(-1))
        else:
            self.x[:bs].copy_(features[0].view(torch.bfloat16))
        buf.topk_idx[:bs].copy_(ids)
        buf.topk_weights[:bs].copy_(coeff)
        self.counts.zero_()
        self.y[:bs].fill_(float("nan"))
        return sample

    def forward(self, bs, *, stats=True, target=None, prequantized=False):
        fp8_fp4_mega_moe(self.y[:bs], self.routed.l1, self.routed.l2, self.buf if target is None else target,
                         x=None if self.x is None or prequantized else self.x[:bs], activation_clamp=10,
                         shared_l1_weights=self.shared.l1, shared_l2_weights=self.shared.l2,
                         cumulative_local_expert_recv_stats=self.counts if stats else None)

    def expected_counts(self, ids):
        hist = np.bincount(ids[ids >= 0], minlength=self.buf.num_experts)
        total = np.sum(self.group.all_gather(hist.tolist(), "physical routes"), axis=0)
        return np.split(total, WORLD)[self.group.rank()]

    def check(self, bs, expected):
        out, counts = self.y[:bs].float().cpu().numpy(), self.counts.cpu().numpy()
        if not np.isfinite(out).all() or not np.array_equal(counts, expected):
            raise ValueError("Invalid output or physical expert counts")
        return out, counts


def workspace(args, config, group, torch):
    rank = group.rank()
    main = SymmBuffer(group, **config["model"], num_max_tokens_per_rank=256 if args.mode == "stress" else 96)
    model = dict(config["model"], num_experts=384, num_topk=3)
    draft = SymmBuffer(group, **model, base=main, num_max_tokens_per_rank=36)
    needs = [b._plan.workspace_bytes for b in (main, draft)]
    stream = main._runtime.stream
    report = dict(max_plan_bytes=max(needs), sum_plan_bytes=sum(needs))
    results = {}

    def memory(label):
        torch.npu.synchronize()
        report[label] = dict(allocated=torch.npu.memory_allocated(), reserved=torch.npu.memory_reserved())
        return report[label]["allocated"]

    def run_step(case, bs, step, graph=None):
        sample = case.install(bs, step)
        expected = case.expected_counts(sample[-2])
        if graph is None:
            case.forward(bs)
        else:
            graph.replay()
        out, counts = case.check(bs, expected)
        return digest(((out.view(np.uint32) >> 16).astype(np.int16), counts))

    with torch.npu.stream(stream):
        shared, sh = weights(None, config, rank, "shared", torch)
        def make(buf, model):
            cfg = dict(config, model=model)
            routed, rh = weights(None, cfg, rank, "routed", torch)
            results[f"weights/{buf.num_experts}"] = rh + sh
            return DeviceCase(buf, cfg, "bf16", group, routed, shared)

        small, large = make(draft, model), make(main, config["model"])
        start = memory("before_forward")
        for case, bs in ((small, 17), (large, 96)):
            for step in (0, 1):
                results[f"{bs}/{step}"] = run_step(case, bs, step)
        allocated = memory("after_forward")
        if not max(needs) <= allocated - start < max(needs) + min(needs) // 2:
            raise ValueError(f"Unexpected shared workspace allocation: {report}")
        if args.mode == "stress":
            for case, sizes in ((small, range(1, 37)), (large, [*range(6, 109, 6), 256])):
                for bs in sizes:
                    run_step(case, bs, 0)
        if args.mode == "graph":
            if args.reference and json.loads((args.reference / f"rank_{rank}.json").read_text())["graph"] != results:
                raise ValueError("Eager outputs or weights differ from reference")
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                large.forward(96)
            for step in (0, 1, 0):
                draft_result = run_step(small, 17, step)
                main_result = run_step(large, 96, step, graph)
                if (draft_result, main_result) != (results[f"17/{step}"], results[f"96/{step}"]):
                    raise ValueError("Alternating draft eager and main replay changed the result")
            views = [large.routed.expert_views(i) for i in (1, 0)]
            large.routed.update_experts([0, 1], *([v[k] for v in views] for k in ("l1", "l2")),
                                        planar_l1=[v["planar_l1"] for v in views], input_layout="prepared", replace=True)
            updated = run_step(large, 96, 0)
            if run_step(large, 96, 0, graph) != updated or updated == results["96/0"]:
                raise ValueError("Captured routed weight update differs from eager")
            del graph
            report["graph"] = results
        main.destroy()
        if run_step(small, 17, 0) != results["17/0"]:
            raise ValueError("Closing root changed the live draft view")
        draft.destroy()
    if allocated - memory("closed") < max(needs):
        raise ValueError(f"Workspace retained after last view closed: {report}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"rank_{rank}.json").write_text(json.dumps(report))


def run(args, config, group, torch):
    bs = config["bs_values"][0]
    rank = group.rank()
    if group.size() != WORLD or int(os.environ["LOCAL_WORLD_SIZE"]) != 16:
        raise ValueError("Requires two hosts with 16 ranks each")
    if args.mode in ("small", "stress", "graph"):
        return workspace(args, config, group, torch)
    folder = args.bank / f"rank_{rank}" if args.bank else None
    meta = json.loads((folder / "bank.json").read_text()) if folder else None
    kind = args.input
    if meta and (meta["input"] != kind or meta["rank"] != rank or meta["config"] != config):
        raise ValueError("Bank identity or model mismatch")
    dest = args.out / f"rank_{rank}"
    dest.mkdir(parents=True, exist_ok=False)
    routed, rh = weights(folder, config, rank, "routed", torch, tiled=args.n256)
    shared, sh = weights(folder, config, rank, "shared", torch)
    weight_hashes = dict(routed=rh, shared=sh)
    if meta and weight_hashes != meta["weights"]:
        raise ValueError("Weight bank checksum mismatch")
    opts = dict(ranks_per_node=16, num_max_tokens_per_rank=bs, **config["model"])
    root = SymmBuffer(group, **opts)
    buf = SymmBuffer(group, base=root, **opts)
    case = DeviceCase(buf, config, kind, group, routed, shared)
    y, x, stats = case.y, case.x, case.counts
    stream = buf._runtime.stream
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        first = case.install(bs, 0, folder)
        if meta and digest(first) != meta["hashes"][0]:
            raise ValueError("Fixed input bank checksum mismatch")
        for _ in range(20):
            case.forward(bs, stats=False)
        stream.synchronize()
        ext = _extension()
        multi_batch = hasattr(buf._plan, "bf16_decode_active")
        schedule = "bf16_decode_active" if multi_batch else "bf16_bs96_active"
        batches = BF16_DECODE_BATCHES if multi_batch else (96,)
        variant = getattr(buf._plan, "ep32_variant", "")
        # Older baseline wheels first shipped native BF16 MX in shared protocol 26.
        supports_mx = getattr(ext, "ep32_protocol", 0) >= 1 or getattr(ext, "api_protocol", 0) >= 26
        native_mx = kind == "bf16" and supports_mx and buf._plan.native_enabled
        if native_mx != variant.startswith("mega_moe_ep32_bf16_mx"):
            raise ValueError(f"Unexpected BF16 entry {variant}")
        dsv = (args.hidden, args.intermediate, args.topk) == (5120, 2304, 6)
        expected_active = native_mx or (kind == "bf16" and bs in batches and dsv
                                        and (args.experts == 416 or (args.experts == 384 and not args.baseline_b78fd2c)))
        tiles = args.intermediate // 128
        plan = dict(protocol=ext.combine_reduce_version, dispatch_qps=ext.dispatch_qps, combine_qps=ext.combine_qps,
                    wave=buf._plan.effective_wave, bf16_decode_active=getattr(buf._plan, schedule), extension=ext.__file__,
                    variant=variant)
        (dest / "plan.json").write_text(json.dumps(plan))
        if (plan["protocol"], plan["dispatch_qps"], plan["combine_qps"], plan["wave"], plan["bf16_decode_active"]) != (
            5, 8, 24, (84 + tiles - 1) // tiles, expected_active
        ):
            raise ValueError(f"Unexpected schedule: {plan}")
        if args.mode == "perf":
            if buf.timer_enabled:
                raise ValueError("Performance comparison requires a timer-off wheel")
            profile(torch, case, dest, bs)
        else:
            if folder:
                with np.load(folder / "golden.npz") as data:
                    gy, gc = data["output"], data["counts"]
                if digest((gy, gc)) != meta["golden_sha256"]:
                    raise ValueError("Invalid bank golden")
            else:
                spec = golden.contract(config, WORLD, bs, kind, "balanced", 0)
                gy, gc, _ = golden.load(args.golden, spec, rank)
            case.install(bs, 0, folder, target=root)
            case.forward(bs, target=root)
            root_result = digest((y.float().cpu().numpy(), stats.cpu().numpy()))
            mixed = None
            if x is not None:
                codes, sf = quantize_input(x.float().cpu().numpy())
                root.x.copy_(torch.from_numpy(codes).view(torch.float8_e4m3fn))
                root.x_sf.view(torch.uint8).reshape(-1).copy_(torch.from_numpy(sf).view(torch.uint8).reshape(-1))
                stats.zero_()
                case.forward(bs, target=root, prequantized=True)
                mixed = digest((y.float().cpu().numpy(), stats.cpu().numpy()))
                if getattr(root._plan, schedule):
                    raise ValueError("Prequantized input selected the BF16 path")
                stats.zero_()
                case.forward(bs, target=root)
                recovered = digest((y.float().cpu().numpy(), stats.cpu().numpy()))
                if getattr(root._plan, schedule) != expected_active or recovered != root_result:
                    raise ValueError("Same-plan BF16 re-entry changed the schedule or result")
            replay = args.mode == "replay"
            if replay:
                case.forward(bs)  # Warm the statistics variant on this view before capture.
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    case.forward(bs)
            results = []
            steps = range(1 if args.mode == "fixed" else STEPS)
            for i, step in enumerate([*steps, *(TAIL if replay else ())]):
                sample = case.install(bs, step, folder)
                checksum = digest(sample)
                if meta and checksum != meta["hashes"][step]:
                    raise ValueError(f"Input checksum mismatch on rank {rank}, step {step}")
                expected = case.expected_counts(sample[-2])
                if replay and (i < STEPS or (i - STEPS) % 2):
                    graph.replay()
                else:
                    case.forward(bs)
                out, counts = case.check(bs, expected)
                if args.mode == "fixed":
                    np.save(dest / "fixed.npy", out)
                    if args.reference:
                        expected = np.load(args.reference / dest.name / "fixed.npy")
                        metrics = error_metrics(out, expected)
                        mismatches = int(np.count_nonzero(out.view(np.uint32) != expected.view(np.uint32)))
                        (dest / "fixed_metrics.json").write_text(json.dumps(dict(metrics, mismatches=mismatches, values=out.size)))
                        if mismatches:
                            raise ValueError(f"Fixed BF16 output differs on rank {rank}: {mismatches}/{out.size}")
                outcome = digest((out, counts))
                if i == 0 and (root_result != outcome or not golden.compare(out, gy)["passed"] or not np.array_equal(counts, gc)):
                    raise ValueError(f"First output disagrees with shared view or CPU golden on rank {rank}")
                results.append([checksum, outcome])
            record = dict(weights=weight_hashes, mixed=mixed, rounds=results[:STEPS])
            if any(a[0] == b[0] or a[1] == b[1] for a, b in zip(results[:STEPS-1], results[1:STEPS])):
                raise ValueError("Adjacent rounds reused input or output")
            if args.reference:
                oracle = json.loads((args.reference / f"rank_{rank}/result.json").read_text())
                if record != oracle or (replay and [results[j] for j in TAIL] != results[STEPS:]):
                    raise ValueError(f"Bitwise baseline mismatch on rank {rank}")
            (dest / "result.json").write_text(json.dumps(record))
    buf.destroy()
    root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("golden", "fixed", "eager", "replay", "perf", "small", "stress", "graph"))
    parser.add_argument("--experts", type=int, default=416)
    parser.add_argument("--bs", type=int, default=96)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate", type=int, default=2304)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--n256", action="store_true", help="Pack both routed projections in N256 layout")
    parser.add_argument("--baseline-b78fd2c", action="store_true", help="Expect the E384 fallback on the original wheel")
    parser.add_argument("--input", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--bank", type=Path, help="Existing fixed input bank, overrides generated inputs")
    for key in ("golden", "reference", "out"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    config = dict(load_config("ep32_bs96", str(args.bs)), shared_fixture="native-fp8")
    if not (1 <= args.bs <= 256 and 1 <= args.topk <= 32 and 32 <= args.experts <= 4096 and args.experts % WORLD == 0
            and 1024 <= args.hidden <= 8192 and args.hidden % (256 if args.n256 else 64) == 0
            and 256 <= args.intermediate <= 4096 and args.intermediate % 128 == 0):
        parser.error("Invalid EP32 decode geometry")
    config["model"].update(num_experts=args.experts, num_topk=args.topk, hidden=args.hidden,
                           intermediate_hidden=args.intermediate)
    if args.mode == "golden":
        if not args.golden:
            parser.error("golden requires --golden")
        golden.prepare(config, WORLD, args.bs, list(range(WORLD)), args.golden, input_kind=args.input)
        return
    default = (args.bs, args.experts, args.hidden, args.intermediate, args.topk) == (96, 416, 5120, 2304, 6)
    if args.mode in ("small", "stress", "graph") and (args.input != "bf16" or not default or args.bank or args.n256):
        parser.error("Workspace modes use the fixed 416/384-expert BF16 fixture")
    needs_golden = args.mode in ("eager", "fixed", "replay") and not (args.bank or args.golden)
    if not args.out or needs_golden or (args.mode == "replay" and not args.reference):
        parser.error("Specify --out, --bank or --golden for accuracy, and --reference for replay")
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    try:
        run(args, config, group, torch)
    except BaseException as exc:
        group.abort(str(exc))
        raise


if __name__ == "__main__":
    main()
