"""Global Clos multi-Buffer precision, ownership and shared-stream regression.

Expected tensors come from the existing Clos CPU golden, never another Buffer.
One Host thread submits old/new operations in the same order on all ranks.
Two compute streams feed one shared communication stream.
"""

import argparse
from copy import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic
import weakref

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

from deep_ep import Buffer, ElasticBuffer
from deep_ep.backends.direct import Config
from deep_ep.backends.direct._native import load_native_module

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as golden


def wait(result):
    if result[-1].event is not None:
        result[-1].current_stream_wait(release_handle=True)
    return result


def submit_dispatch(buffer, args, rank, delta, handle=None, reuse_bytes=0, *, weighted=True):
    x = golden._to_npu(golden._make_dispatch_x(rank, args, delta))
    kwargs = dict(allocate_on_comm_stream=args.allocate_on_comm_stream)
    if args.api == "v1":
        kwargs.update(config=Config(args.num_aiv), async_finish=True)
    else:
        kwargs.update(num_sms=args.num_aiv, async_with_compute_stream=True, do_expand=args.expand)
    if handle is not None:
        return buffer.dispatch(x, handle=handle, **kwargs)
    idx = golden._make_topk_idx(rank, args).to("npu")
    weights = golden._make_weights(rank, args).to("npu") if weighted else None
    experts = args.ep_size * args.experts_per_rank
    kwargs.update(topk_idx=idx, topk_weights=weights)
    if args.api == "v1":
        counts, _, per_expert, membership, event = buffer.get_dispatch_layout(
            idx,
            experts,
            config=kwargs["config"],
            async_finish=True,
            allocate_on_comm_stream=args.allocate_on_comm_stream,
        )
        golden._assert_layout_count_storage((counts, None, per_expert, membership), args)
        if reuse_bytes:
            # This caller-stream work is newer than the explicit layout event.
            overwrite_blocks(reuse_bytes)
        kwargs.update(
            num_tokens_per_rank=counts,
            num_tokens_per_expert=per_expert,
            is_token_in_rank=membership,
            previous_event=event,
            expert_alignment=1,
        )
    else:
        kwargs.update(num_experts=experts)
    result = buffer.dispatch(x, **kwargs)
    native = load_native_module()
    if native.last_dispatch_channel_metadata():
        assert native.last_dispatch_metadata_options() & (1 << 3), "fresh metadata did not use the SHMEM tail"
    return result


def dispatch(buffer, args, rank, delta=0.0, handle=None):
    out = wait(submit_dispatch(buffer, args, rank, delta, handle))
    if handle is not None:
        return out[0], out[1], out[2], handle
    return out[0], out[1], out[2], out[4] if args.api == "v1" else out[3]


def overwrite_blocks(nbytes):
    # Keep several matching allocations live to exercise more than one free block.
    blocks = [torch.empty(nbytes, dtype=torch.uint8, device="npu") for _ in range(3)]
    for block in blocks:
        block.fill_(0xA5)


def check_early_release(buffer, args, rank, caller, consumer, reference_handle):
    layout = reference_handle if args.api == "v1" else reference_handle._dispatch_layout
    route_bytes = layout[0].untyped_storage().nbytes()
    indices = golden._make_topk_idx(rank, args)
    comm = buffer.get_comm_stream()
    shape = copy(args)
    for on_comm in (False, True):
        shape.allocate_on_comm_stream = on_comm
        for read_handle in (False, True):
            with torch.npu.stream(caller):
                out = submit_dispatch(buffer, shape, rank, 12.0, reuse_bytes=0 if on_comm else route_bytes)
            data = (*out[:3], None)
            if read_handle:
                with torch.npu.stream(consumer):
                    out[-1].current_stream_wait(release_handle=True)
                    handle = out[4] if args.api == "v1" else out[3]
                    rows = handle if args.api == "v1" else handle._dispatch_layout
                    saved_head = rows[5].clone()
                    saved_src = rows[3].clone()
                    if args.api == "v2":
                        saved_idx = handle.topk_idx.clone()
                    del rows, handle
            # Drop the only new handle and completion wrapper before any host
            # wait. In the abandoned case even the consumer wait is omitted.
            del out
            with torch.npu.stream(comm if on_comm else caller):
                overwrite_blocks(route_bytes)
            # Index-only packing ends at the same SHMEM boundary as the previous weights.
            # Reuse that tail before checking the retained outputs of the weighted call.
            with torch.npu.stream(caller):
                replacement = wait(submit_dispatch(buffer, shape, rank, 13.0, weighted=False))
            caller.synchronize()
            if read_handle:
                consumer.synchronize()
            check_dispatch(data, shape, rank, 12.0, check_handle=False)
            check_dispatch(replacement, shape, rank, 13.0, check_handle=False, weighted=False)
            del replacement
            if read_handle:
                ref = golden._dispatch_reference_plan(rank, shape)
                golden._assert_equal("released handle head", saved_head, ref["send_head"])
                golden._assert_equal("released handle src", saved_src, ref["recv_src_idx"])
                if args.api == "v2":
                    golden._assert_equal("released handle indices", saved_idx, indices)


def check_dispatch(out, args, rank, delta=0.0, cached=False, *, check_handle=True, weighted=True):
    ref = golden._dispatch_reference(rank, args, delta=delta)
    expected_x = ref["recv_x"]
    expected_weights = ref["recv_topk_weights"]
    if args.expand:
        expanded = golden._permute_reference(expected_x, ref["recv_topk_idx"], expected_weights, ref["expert_counts"])
        expected_x = expanded["expanded_x"]
        expected_weights = expanded["expanded_topk_weights"]
    if args.inject_error:
        golden._x_tensor(expected_x).view(-1)[0] += 1
    golden._assert_equal("multi-buffer dispatch", out[0], expected_x)
    if not cached:
        if args.expand:
            assert out[1] is None
        else:
            golden._assert_equal("multi-buffer topk", out[1], ref["recv_topk_idx"])
        if weighted:
            golden._assert_equal("multi-buffer weights", out[2], expected_weights)
        else:
            assert out[2] is None
    if not cached and check_handle:
        layout = out[3] if args.api == "v1" else out[3]._dispatch_layout
        golden._assert_equal("multi-buffer src_idx", layout[3], ref["recv_src_idx"])
        golden._assert_equal("multi-buffer send_head", layout[5], ref["send_head"])
        # Reconstruct both endpoints from the independent CPU routing reference.
        # Ignore the padding between TX and RX, which no kernel consumes.
        assert out[3]._route_topk == args.num_topk
        plan = out[3]._combine_plan
        stride = (args.ep_size + 7) // 8 * 8
        counts = torch.diff(ref["rank_prefix"], dim=0, prepend=torch.zeros_like(ref["rank_prefix"][:1]))
        bases = counts.cumsum(dim=1, dtype=torch.int32) - counts
        ends = ref["local_channel_prefix"]
        starts = torch.cat((torch.zeros_like(ends[:, :1]), ends[:, :-1]), dim=1)
        golden._assert_equal("combine TX bases", plan[: args.ep_size], bases[:, rank])
        golden._assert_equal("combine RX starts", plan[stride:].view_as(starts), starts + bases[rank, :, None])


def combine(buffer, out, args, rank, delta=0.0):
    kwargs = dict(topk_weights=out[2], allocate_on_comm_stream=args.allocate_on_comm_stream)
    if args.api == "v1":
        kwargs.update(config=Config(args.num_aiv), async_finish=True)
    else:
        kwargs.update(num_sms=args.num_aiv, async_with_compute_stream=True)
    value = out[0]
    if isinstance(value, tuple):
        value = golden._dequantize_x(tuple(t.cpu() for t in value), golden._compute_dtype(args)).to("npu")
    result = wait(buffer.combine(value, out[3], **kwargs))
    expected, weights = golden._combine_reference(rank, args, delta=delta)
    if args.expand:
        # Identity experts: each valid expert route returns the source token.
        # Aggregate rounds each destination's sum to the payload dtype before
        # combine accumulates destinations in FP32, in ascending rank order.
        source = golden._dequantize_x(golden._make_dispatch_x(rank, args, delta), golden._compute_dtype(args))
        routes = golden._make_topk_idx(rank, args)
        total = torch.zeros_like(source, dtype=torch.float32)
        for peer in range(args.ep_size):
            local = torch.zeros_like(total)
            for route in range(args.num_topk):
                selected = (routes[:, route] >= peer * args.experts_per_rank) & (
                    routes[:, route] < (peer + 1) * args.experts_per_rank
                )
                local[selected] += source[selected].float()
            total += local.to(source.dtype).float()
        expected = total.to(source.dtype)
    golden._assert_equal("multi-buffer combine", result[0], expected)
    if out[2] is not None:
        golden._assert_equal("multi-buffer combined weights", result[1], weights)


def run_rank(local_rank, args):
    rank = args.node_rank * (args.ep_size // args.nnodes) + local_rank
    device = args.first_device + local_rank
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(device), WORLD_SIZE=str(args.ep_size))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", init_method=args.dist_init_method, rank=rank, world_size=args.ep_size)
    group = dist.group.WORLD
    args.num_channels = 32
    small = copy(args)
    small.num_tokens = args.small_tokens
    fp8 = args.dtype == "fp8"
    v1_size = Config(args.num_aiv).get_nvl_buffer_size_hint(
        args.hidden * (1 if fp8 else 2),
        args.ep_size,
        args.num_tokens,
        num_topk=args.num_topk,
        use_fp8_dispatch=fp8,
        machine_type="global_clos",
    )
    v2_size = ElasticBuffer.get_buffer_size_hint(
        group, args.num_tokens, args.hidden, args.num_topk, fp8, machine_type="global_clos"
    )
    assert v1_size == v2_size
    size_hint = v1_size if args.api == "v1" else v2_size

    def create(capacity, shape):
        kw = dict(machine_type="global_clos", explicitly_destroy=True, num_max_tokens_per_rank=shape.num_tokens)
        if args.api == "v1":
            return Buffer(group, num_nvl_bytes=capacity, **kw)
        return ElasticBuffer(group, capacity, hidden=args.hidden, num_topk=args.num_topk, use_fp8_dispatch=fp8, **kw)

    def release(owner):
        if not args.abort_local:
            owner.destroy()
            return
        # HCCL is an independent control group. Drain old work before either
        # cohort releases, then make the other cohort wait outside SHMEM.
        torch.npu.synchronize()
        for cohort in (0, 1):
            dist.barrier(group=group)
            torch.npu.synchronize()
            if rank % 2 == cohort:
                owner.abort_local()
                owner.abort_local()
        dist.barrier(group=group)
        torch.npu.synchronize()

    print(f"MULTI_BUFFER_STAGE rank={rank} pid={os.getpid()} stage=create_old", flush=True)
    old = create(size_hint, small)
    pending = dispatch(old, small, rank)
    check_dispatch(pending, small, rank)
    old_ref = weakref.ref(old)
    cached_buffer = old
    # Exact customer lifetime: new construction happens while old outputs and
    # an unconsumed combine handle remain live.
    print(f"MULTI_BUFFER_STAGE rank={rank} stage=create_new", flush=True)
    buffer = create(2 * size_hint, args)
    assert old._native.get_comm_meta_ptr() != buffer._native.get_comm_meta_ptr()
    assert old._native.get_workspace_ptr() != buffer._native.get_workspace_ptr()
    newer = dispatch(buffer, args, rank, delta=8.0)
    check_dispatch(newer, args, rank, delta=8.0)
    combine(buffer, newer, args, rank, delta=8.0)
    del old
    gc.collect()
    assert old_ref() is cached_buffer
    del cached_buffer
    gc.collect()
    assert old_ref() is not None, "unconsumed handle must retain its Buffer"
    cached_buffer = old_ref()
    check_dispatch(pending, small, rank)
    combine(cached_buffer, pending, small, rank)
    # Wrong-owner handles must be rejected before any communication is posted.
    try:
        dispatch(buffer, args, rank, handle=pending[3])
    except (ValueError, RuntimeError) as error:
        assert "handle" in str(error).lower() or "buffer" in str(error).lower(), str(error)
    else:
        raise AssertionError("foreign Buffer handle accepted")

    comm_stream = cached_buffer.get_comm_stream()
    assert buffer.get_comm_stream() is comm_stream, "Buffers must share the device communication stream"
    compute_streams = [torch.npu.Stream(device=device), torch.npu.Stream(device=device)]
    stream_ids = [stream.npu_stream for stream in compute_streams]
    assert stream_ids[0] != stream_ids[1]
    assert all(stream_id != comm_stream.npu_stream for stream_id in stream_ids)
    check_early_release(cached_buffer, small, rank, *compute_streams, pending[3])
    owners = [("old", cached_buffer, small, 16.0), ("new", buffer, args, 32.0)]
    first_outputs = []
    print(
        f"MULTI_BUFFER_STAGE rank={rank} stage=shared_comm_stream "
        f"requested_aiv={args.num_aiv} device_aiv={buffer._native.num_device_aiv()} "
        f"comm_stream={comm_stream.npu_stream} compute_streams={stream_ids}",
        flush=True,
    )

    def trace(name, stream, stage, cycle):
        if args.trace_workers:
            print(
                f"MULTI_BUFFER_WORKER rank={rank} buffer={name} stream={stream.npu_stream} "
                f"comm_stream={comm_stream.npu_stream} cycle={cycle} stage={stage} monotonic={monotonic()}",
                flush=True,
            )

    for cycle in range(args.cycles + 1):
        cycle_name = "fresh" if cycle == 0 else cycle - 1
        outputs = []
        # Enqueue both dispatches before checking their tensors on CPU. The
        # compute streams stay distinct, but communication has one rank-consistent
        # order. No Host thread races or inter-Buffer device synchronization.
        for (name, owner, shape, offset), stream in zip(owners, compute_streams):
            with torch.npu.stream(stream):
                trace(name, stream, "dispatch_enter", cycle_name)
                handle = None if cycle == 0 else first_outputs[len(outputs)][3]
                outputs.append(dispatch(owner, shape, rank, offset + cycle, handle))
                trace(name, stream, "dispatch_returned", cycle_name)
        if cycle == 0:
            first_outputs = outputs
            # Two fresh handles per Buffer are live before replaying the first cycle.
            live = [(pending, small), (newer, args)]
            live.extend((out, owner[2]) for out, owner in zip(outputs, owners))
            bases = {golden._assert_dispatch_route_storage(out[3], shape) for out, shape in live}
            assert len(bases) == len(live), "fresh dispatches must not share routing storage"
            if args.expand:
                for out, shape in live:
                    handle = out[3]
                    permute_base = golden._assert_permute_route_storage(
                        handle._permute_layout[:3], handle.num_recv_tokens, shape
                    )
                    assert permute_base not in bases, "live Permute handles must own separate storage"
                    bases.add(permute_base)
        for i, ((name, owner, shape, offset), stream) in enumerate(zip(owners, compute_streams)):
            with torch.npu.stream(stream):
                check_dispatch(outputs[i], shape, rank, offset + cycle, cached=cycle != 0)
                trace(name, stream, "combine_enter", cycle_name)
                combine(owner, outputs[i], shape, rank, offset + cycle)
                trace(name, stream, "combine_checked", cycle_name)
                check_dispatch(first_outputs[i], shape, rank, offset)
    for (name, _, _, _), stream in zip(owners, compute_streams):
        trace(name, stream, "stream_sync_enter", "final")
        stream.synchronize()
        trace(name, stream, "stream_sync_done", "final")
    check_dispatch(pending, small, rank)
    # Destroy either instance independently, then reuse the freed ID while the
    # other Buffer remains capable of dispatch/combine with its old handle.
    print(f"MULTI_BUFFER_STAGE rank={rank} stage=destroy_and_recreate", flush=True)
    release(cached_buffer)
    # Completed public outputs own their storage across either teardown.
    check_dispatch(pending, small, rank, check_handle=not args.abort_local)
    replacement = create(size_hint, small)
    assert replacement.get_comm_stream() is comm_stream
    assert buffer.get_comm_stream() is comm_stream
    latest = dispatch(replacement, small, rank, 48.0)
    check_dispatch(latest, small, rank, 48.0)
    combine(replacement, latest, small, rank, 48.0)
    # newer's handle is retained across all operations on the other instance.
    after = dispatch(buffer, args, rank, 56.0, newer[3])
    check_dispatch(after, args, rank, 56.0, cached=True)
    combine(buffer, after, args, rank, 56.0)
    release(buffer)
    check_dispatch(newer, args, rank, 8.0, check_handle=not args.abort_local)
    again = dispatch(replacement, small, rank, 64.0, latest[3])
    check_dispatch(again, small, rank, 64.0, cached=True)
    combine(replacement, again, small, rank, 64.0)
    release(replacement)
    check_dispatch(latest, small, rank, 48.0, check_handle=not args.abort_local)
    providers = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1]
        if path.startswith("/") and any(n in path for n in ("libshmem", "libdeepep", "/_clos_C.", "/_C.")):
            providers[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    print(
        "MULTI_BUFFER_PASSED "
        + json.dumps(
            dict(
                rank=rank,
                api=args.api,
                cycles=args.cycles,
                num_aiv=args.num_aiv,
                shared_communication_stream=True,
                local_abort=args.abort_local,
                communication_stream=comm_stream.npu_stream,
                submission_order="old_then_new",
                tokens=[small.num_tokens, args.num_tokens],
                hidden=args.hidden,
                dtype=args.dtype,
                expand=args.expand,
                capacities=[size_hint, 2 * size_hint],
                streams=stream_ids,
                libraries=providers,
            )
        ),
        flush=True,
    )
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api", choices=("v1", "v2"), required=True)
    p.add_argument("--ep-size", type=int, default=8)
    p.add_argument("--nnodes", type=int, default=1)
    p.add_argument("--node-rank", type=int, default=0)
    p.add_argument("--first-device", type=int, default=0)
    p.add_argument("--small-tokens", type=int, default=17)
    p.add_argument("--num-tokens", type=int, default=129)
    p.add_argument("--hidden", type=int, default=6144)
    p.add_argument("--num-topk", type=int, default=8)
    p.add_argument("--experts-per-rank", type=int, default=32)
    p.add_argument("--num-aiv", type=int, default=32)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp8"), default="bf16")
    p.add_argument("--abort-local", action="store_true", help="Release each Buffer one rank cohort at a time")
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--seed", type=int, default=20260823)
    p.add_argument("--dist-init-method", default="tcp://127.0.0.1:29780")
    p.add_argument("--allocate-on-comm-stream", action="store_true")
    p.add_argument("--trace-workers", action="store_true", help="Log worker phases without adding device waits")
    p.add_argument(
        "--serialize-streams",
        action="store_true",
        help="Compatibility flag; ordered shared-stream submission is always used",
    )
    p.add_argument("--inject-error", action="store_true")
    p.add_argument("--expand", action="store_true", help="V2 expert-expanded dispatch and aggregate/combine")
    args = p.parse_args()
    if args.expand and args.api != "v2":
        p.error("--expand requires --api v2")
    if args.nnodes < 1 or args.ep_size < 2 or args.ep_size % args.nnodes:
        p.error("--ep-size must be divisible by positive --nnodes")
    if not 0 <= args.node_rank < args.nnodes:
        p.error("--node-rank must be in [0, nnodes)")
    local_size = args.ep_size // args.nnodes
    if args.first_device < 0 or args.first_device + local_size > 8:
        p.error("each node must use at most eight local devices")
    if args.nnodes > 1 and args.dist_init_method == "tcp://127.0.0.1:29780":
        p.error("multi-node runs require a shared, reachable --dist-init-method")
    args.expert_alignment = 1
    mp.spawn(run_rank, args=(args,), nprocs=local_size, join=True)


if __name__ == "__main__":
    main()
