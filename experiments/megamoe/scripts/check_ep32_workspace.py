"""Two-host torchrun check for shared EP32 scratch capacity, lifetime and graph replay."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from check_ep32_replay import WORLD, digest, input_at, weights
from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer, fp8_fp4_mega_moe
from deep_ep_experimental.megamoe.benchmark import load_config


def check_graph(torch, group, config, main, draft, reference):
    rank = group.rank()
    routed, rh = weights(None, config, rank, "routed", torch)
    shared, sh = weights(None, config, rank, "shared", torch)
    stream = main._runtime.stream
    result = {"weights": rh + sh}
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        calls = []
        for buf, bs in ((draft, 17), (main, 96)):
            cfg = dict(config, bs_values=[bs], model=dict(config["model"], num_topk=buf.num_topk))
            x = torch.empty((bs, buf.hidden), device=buf.x.device, dtype=torch.bfloat16)
            y = torch.empty_like(x)
            counts = torch.empty(buf.num_experts // WORLD, device=x.device, dtype=torch.int32)
            calls.append((buf, cfg, x, y, counts))

        def install(call, step):
            buf, cfg, x, y, counts = call
            raw, ids, coeff = input_at(None, cfg, "bf16", rank, step)
            x.copy_(torch.from_numpy(raw).view(torch.bfloat16))
            buf.topk_idx[:len(x)].copy_(torch.from_numpy(ids))
            buf.topk_weights[:len(x)].copy_(torch.from_numpy(coeff))
            counts.zero_()
            y.fill_(float("nan"))
            hist = np.bincount(ids.ravel(), minlength=buf.num_experts)
            return np.split(np.sum(group.all_gather(hist.tolist(), "route counts"), axis=0), WORLD)[rank]

        def launch(call):
            buf, _, x, y, counts = call
            fp8_fp4_mega_moe(y, routed.l1, routed.l2, buf, x=x, activation_clamp=10,
                             shared_l1_weights=shared.l1, shared_l2_weights=shared.l2,
                             cumulative_local_expert_recv_stats=counts)

        def output(call, expected):
            y, counts = call[-2:]
            actual = counts.cpu().numpy()
            if not np.array_equal(expected, actual) or not torch.isfinite(y).all().item():
                raise ValueError("Invalid output or physical expert counts")
            return digest((y.view(torch.int16).cpu().numpy(), actual))

        for step in (0, 1):
            for call in calls:
                expected = install(call, step)
                launch(call)
                result[f"{len(call[2])}/{step}"] = output(call, expected)
        if reference and json.loads(reference.read_text())["graph"] != result:
            raise ValueError("Eager BF16 output, expert counts or weights differ from the baseline")
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            launch(calls[1])
        for step in (0, 1, 0):
            for i, call in enumerate(calls):
                expected = install(call, step)
                if i == 1:
                    graph.replay()
                else:
                    launch(call)
                if output(call, expected) != result[f"{len(call[2])}/{step}"]:
                    raise ValueError("Alternating BS17 eager and BS96 replay changed the result")
        stream.synchronize()
        del graph
    return result


def run(args, group, torch):
    if group.size() != WORLD or int(os.environ["LOCAL_WORLD_SIZE"]) != 16:
        raise ValueError("Expected two 16-rank hosts")
    config = load_config("ep32_bs96")
    stress = args.mode == "stress"
    main = SymmBuffer(group, **config["model"], num_max_tokens_per_rank=256 if stress else 96,
                      num_max_configs=64, ranks_per_node=16)
    draft = SymmBuffer(group, **dict(config["model"], num_topk=3), base=main,
                       num_max_tokens_per_rank=256 if stress else 36, ranks_per_node=16)
    report = {}
    name = f"rank_{group.rank()}.json"

    def snapshot(label):
        torch.npu.synchronize()
        report[label] = dict(allocated=torch.npu.memory_allocated(), reserved=torch.npu.memory_reserved(),
                             peak_allocated=torch.npu.max_memory_allocated(), peak_reserved=torch.npu.max_memory_reserved())
        return report[label]["allocated"]

    torch.npu.reset_peak_memory_stats()
    start = snapshot("before_prepare")
    draft.prepare(17)
    snapshot("draft17")
    if args.mode != "graph":
        for bs in range(1, 37):
            draft.prepare(bs)
        snapshot("draft_all")
    for bs in ([*range(6, 109, 6), 256] if stress else [96]):
        main.prepare(bs)
    allocated = snapshot("prepared")
    needs = [p.workspace_bytes for view in (main, draft) for p in view._plans.values()]
    report.update(plans=len(needs), max_plan_bytes=max(needs), sum_plan_bytes=sum(needs))
    if args.mode == "graph":
        report["graph"] = check_graph(torch, group, config, main, draft, args.reference / name if args.reference else None)
    elif not max(needs) <= allocated - start < max(needs) + min(needs) // 2:
        raise ValueError(f"Unexpected shared workspace allocation: {report}")
    main.destroy()
    draft.prepare(17)
    snapshot("root_closed")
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
