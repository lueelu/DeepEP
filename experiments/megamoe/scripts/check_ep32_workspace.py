"""Two-host torchrun check for shared EP32 scratch capacity, lifetime and graph replay."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from check_ep32_replay import WORLD, digest, input_at, weights
from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer, fp8_fp4_mega_moe
from deep_ep_experimental.megamoe.benchmark import load_config


def run(args, group, torch):
    rank = group.rank()
    if group.size() != WORLD or int(os.environ["LOCAL_WORLD_SIZE"]) != 16:
        raise ValueError("Expected two 16-rank hosts")
    config = load_config("ep32_bs96")
    main_capacity = 256 if args.mode == "stress" else 96
    main = SymmBuffer(group, **config["model"], num_max_tokens_per_rank=main_capacity)
    draft_model = dict(config["model"], num_experts=384, num_topk=3)
    draft = SymmBuffer(group, **draft_model, base=main, num_max_tokens_per_rank=36)
    stream = main._runtime.stream
    name = f"rank_{rank}.json"
    report = {}
    result = {}

    def snapshot(label):
        torch.npu.synchronize()
        report[label] = dict(allocated=torch.npu.memory_allocated(), reserved=torch.npu.memory_reserved())
        return report[label]["allocated"]

    with torch.npu.stream(stream):
        shared, sh = weights(None, config, rank, "shared", torch)
        calls = []
        for buf, model in ((draft, draft_model), (main, config["model"])):
            cfg = dict(config, model=model)
            routed, rh = weights(None, cfg, rank, "routed", torch)
            result[f"weights/{buf.num_experts}"] = rh + sh
            x = torch.empty_like(buf.x, dtype=torch.bfloat16)
            y = torch.empty_like(x)
            counts = torch.empty(buf.num_experts // WORLD, device=x.device, dtype=torch.int32)
            calls.append((buf, cfg, routed, x, y, counts))

        def install(call, bs, step):
            buf, cfg, _, x, y, counts = call
            raw, ids, coeff = input_at(None, dict(cfg, bs_values=[bs]), "bf16", rank, step)
            x[:bs].copy_(torch.from_numpy(raw).view(torch.bfloat16))
            buf.topk_idx[:bs].copy_(torch.from_numpy(ids))
            buf.topk_weights[:bs].copy_(torch.from_numpy(coeff))
            counts.zero_()
            y[:bs].fill_(float("nan"))
            hist = np.bincount(ids.ravel(), minlength=buf.num_experts)
            return np.split(np.sum(group.all_gather(hist.tolist(), "route counts"), axis=0), WORLD)[rank]

        def launch(call, bs):
            buf, _, routed, x, y, counts = call
            fp8_fp4_mega_moe(y[:bs], routed.l1, routed.l2, buf, x=x[:bs], activation_clamp=10,
                             shared_l1_weights=shared.l1, shared_l2_weights=shared.l2,
                             cumulative_local_expert_recv_stats=counts)

        def check(call, bs, expected):
            y, counts = call[-2:]
            actual = counts.cpu().numpy()
            if not np.array_equal(expected, actual) or not torch.isfinite(y[:bs]).all().item():
                raise ValueError("Invalid BF16 output or physical expert counts")
            return digest((y[:bs].view(torch.int16).cpu().numpy(), actual))

        needs = [view._plan.workspace_bytes for view in (main, draft)]
        start = snapshot("before_forward")
        for call, bs in zip(calls, (17, 96)):
            for step in (0, 1):
                expected = install(call, bs, step)
                launch(call, bs)
                result[f"{bs}/{step}"] = check(call, bs, expected)
        allocated = snapshot("after_forward")
        report.update(max_plan_bytes=max(needs), sum_plan_bytes=sum(needs))
        if not max(needs) <= allocated - start < max(needs) + min(needs) // 2:
            raise ValueError(f"Unexpected shared workspace allocation: {report}")
        if args.mode == "stress":
            for call, sizes in zip(calls, (range(1, 37), [*range(6, 109, 6), 256])):
                for bs in sizes:
                    expected = install(call, bs, 0)
                    launch(call, bs)
                    check(call, bs, expected)
        if args.mode == "graph":
            if args.reference and json.loads((args.reference / name).read_text())["graph"] != result:
                raise ValueError("Eager BF16 output, expert counts or weights differ from the reference")
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                launch(calls[1], 96)
            for step in (0, 1, 0):
                for i, (call, bs) in enumerate(zip(calls, (17, 96))):
                    expected = install(call, bs, step)
                    if i == 1:
                        graph.replay()
                    else:
                        launch(call, bs)
                    if check(call, bs, expected) != result[f"{bs}/{step}"]:
                        raise ValueError("Alternating draft eager and main graph changed the result")
            # Swap two physical expert slots after capture, keeping the device address table stable.
            owner = calls[1][2]
            views = [owner.expert_views(i) for i in (1, 0)]
            owner.update_experts([0, 1], *([v[key] for v in views] for key in ("l1", "l2")),
                                 planar_l1=[v["planar_l1"] for v in views], input_layout="prepared", replace=True)
            expected = install(calls[1], 96, 0)
            launch(calls[1], 96)
            updated = check(calls[1], 96, expected)
            expected = install(calls[1], 96, 0)
            graph.replay()
            if check(calls[1], 96, expected) != updated or updated == result["96/0"]:
                raise ValueError("Captured routed weight update differs from eager")
            del graph
            report["graph"] = result
        main.destroy()
        expected = install(calls[0], 17, 0)
        launch(calls[0], 17)
        if check(calls[0], 17, expected) != result["17/0"]:
            raise ValueError("Closing the root changed the live draft view")
        draft.destroy()
    if allocated - snapshot("closed") < max(needs):
        raise ValueError(f"Workspace still allocated after last view closed: {report}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / name).write_text(json.dumps(report))


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("small", "stress", "graph"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Compare graph-mode results with the baseline wheel")
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    try:
        run(args, group, torch)
    except BaseException as exc:
        group.abort(str(exc))
        raise
