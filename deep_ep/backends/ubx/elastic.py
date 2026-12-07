# Copyright (c) 2026, Lu Lu
"""Tensor/handle adapter for the isolated UBX route-plan kernel."""

import os

from ..._native import npu_api, require_native
from ..._runtime import runtime_of
from ...utils.event import EventHandle, EventOverlap


def _parse_ep16_combine_path():
    value = os.environ.get("DEEPEP_UBX_EP16_COMBINE_PATH", "pair").strip().lower()
    if value not in ("pair", "direct", "plane8", "group4_fast"):
        raise ValueError("DEEPEP_UBX_EP16_COMBINE_PATH must be pair, direct, plane8 or group4_fast")
    return value


def _parse_group4_sameplane():
    value = os.environ.get("DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE", "0")
    if value not in ("0", "1"):
        raise ValueError("Group4Fast sameplane must be 0 or 1")
    return int(value)


def _check_group4_sameplane(handle):
    value = _parse_group4_sameplane()
    if getattr(handle, "ubx_group4_sameplane", None) != value:
        raise ValueError("Group4Fast sameplane differs from Dispatch handle; redispatch in a new Session")
    return value


def _parse_ep16_combine_mode() -> int:
    raw = os.environ.get("DEEPEP_UBX_EP16_COMBINE_MODE", "v1").strip().lower()
    mapping = {
        "0": 0,
        "v0": 0,
        "raw": 0,
        "1": 1,
        "v1": 1,
        "fp32": 1,
        "pair_fp32": 1,
        "2": 2,
        "v2": 2,
        "bf16": 2,
        "pair_bf16": 2,
    }
    if raw not in mapping:
        raise ValueError(f"Unsupported DEEPEP_UBX_EP16_COMBINE_MODE={raw!r}; expected v0/v1/v2 or 0/1/2")
    return mapping[raw]


def combine(
    buffer,
    x,
    handle,
    topk_weights,
    bias,
    num_compute_units,
    num_qps,
    previous_event,
    previous_event_before_epilogue,
    async_with_compute_stream,
    allocate_on_comm_stream,
):
    import torch

    runtime = runtime_of(buffer)
    runtime.ensure_alive()
    combine_path = _parse_ep16_combine_path()
    if handle._buffer_token is not buffer._handle_token or handle.metadata_only:
        raise ValueError("UBX Combine requires this buffer's successful LL Dispatch handle")
    if not handle.do_expand or handle.expert_alignment != 1:
        raise NotImplementedError("UBX Combine requires expanded, unpadded LL rows")
    if topk_weights is not None:
        raise NotImplementedError("LL Combine applies Dispatch weights from the handle; pass topk_weights=None")
    if type(async_with_compute_stream) is not bool or type(allocate_on_comm_stream) is not bool:
        raise TypeError("Stream options must be bool")
    if previous_event is not None and not allocate_on_comm_stream:
        raise ValueError("previous_event requires allocate_on_comm_stream=True")
    for dependency in (previous_event, previous_event_before_epilogue):
        if dependency is not None and (not isinstance(dependency, EventHandle) or dependency._device != runtime.device):
            raise ValueError("Combine events must belong to the buffer NPU")
    b, k, h, e = handle.num_tokens, handle.num_topk, handle.hidden, handle.num_experts
    if (
        not isinstance(x, torch.Tensor)
        or x.dtype not in (torch.bfloat16, torch.float16)
        or tuple(x.shape) != (handle.num_expanded_tokens, h)
        or not x.is_contiguous()
        or x.requires_grad
        or x.device.type != "npu"
        or x.device.index != runtime.device
    ):
        raise ValueError("UBX Combine requires contiguous BF16/FP16 expert output on the buffer NPU")
    biases = () if bias is None else bias if isinstance(bias, tuple) else (bias,)
    if len(biases) > 2 or (isinstance(bias, tuple) and len(biases) != 2):
        raise ValueError("bias must be a Tensor or a pair of Tensors")
    for value in biases:
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != (b, h)
            or value.dtype != x.dtype
            or value.device != x.device
            or not value.is_contiguous()
            or value.requires_grad
        ):
            raise ValueError("Combine bias must match the output shape, dtype and device")

    native, npu = require_native("ElasticBuffer.combine"), npu_api()
    cores = native.low_latency_core_config()["active_aiv"]
    if type(num_compute_units) is not int or num_compute_units not in (0, cores):
        raise ValueError("UBX Combine uses the active AIV count pinned by Dispatch")
    if type(num_qps) is not int or num_qps not in (0, cores):
        raise ValueError("UBX Combine uses one QP per active physical AIV")
    dtype = str(x.dtype).removeprefix("torch.")
    use_ep16_mte = (
        runtime.world_size == 16
        and getattr(handle, "ubx_combine_meta_version", 0) == 1
    )
    plane8 = combine_path == "plane8"
    group4_fast = combine_path == "group4_fast"
    if (plane8 or group4_fast) and not use_ep16_mte:
        raise ValueError("Plane8 Combine requires an EP16 Dispatch metadata handle")
    if use_ep16_mte:
        if x.dtype != torch.bfloat16:
            raise ValueError("UBX EP16 Combine supports bfloat16 expert output only")
        combine_mode = _parse_ep16_combine_mode()
        direct = combine_path == "direct"
        if plane8 and combine_mode != 2:
            raise ValueError("Plane8 Combine requires BF16 partial mode v2")
        if plane8 and any(getattr(handle, name, None) is None for name in
                          ("ubx_plane8_source_plan", "ubx_owner_weights", "ubx_direct_weights")):
            raise ValueError("Plane8 Combine requires plane8 metadata and an owned weight snapshot")
        if group4_fast and combine_mode != 2:
            raise ValueError("group4_fast Combine requires BF16 partial mode v2")
        if group4_fast and any(getattr(handle, name, None) is None for name in
                               ("ubx_group4_source_plan", "ubx_group4_owner_weights", "ubx_direct_weights")):
            raise ValueError("group4_fast Combine requires group4 metadata and an owned weight snapshot")
        if group4_fast:
            sameplane = _check_group4_sameplane(handle)
        if direct and combine_mode != 1:
            raise ValueError("Direct Combine requires FP32 mode v1")
        if direct and getattr(handle, "ubx_direct_weights", None) is None:
            raise ValueError("Direct Combine requires a Dispatch handle with an owned weight snapshot")
        capacity_rows = getattr(handle, "ubx_capacity_rows", None)
        if not isinstance(capacity_rows, int) or capacity_rows <= 0:
            raise ValueError("UBX EP16 Combine handle is missing valid ubx_capacity_rows")
        with runtime.notify_lock:
            if runtime.notify_failed:
                raise RuntimeError("A previous communication launch failed; restart the distributed job")
            producer = previous_event if previous_event is not None else EventHandle()
            output = None if allocate_on_comm_stream else torch.empty((b, h), dtype=x.dtype, device=x.device)
            try:
                with npu.stream(runtime.stream):
                    producer.current_stream_wait()
                    if previous_event_before_epilogue is not None:
                        previous_event_before_epilogue.current_stream_wait()
                    if output is None:
                        output = torch.empty((b, h), dtype=x.dtype, device=x.device)
                    tensors = {
                        "input": x,
                        "output": output,
                        "send_counts": handle.send_counts,
                        "ubx_row_meta": handle.ubx_row_meta,
                        "ubx_source_plan": handle.ubx_source_plan,
                        "ubx_pair_plan": handle.ubx_pair_plan,
                        "comm_args": runtime.low_latency_comm_args,
                    }
                    if direct or plane8 or group4_fast:
                        tensors.pop("ubx_pair_plan")
                        tensors["source_weights"] = handle.ubx_direct_weights
                    if plane8:
                        tensors.pop("ubx_source_plan")
                        tensors["ubx_plane8_source_plan"] = handle.ubx_plane8_source_plan
                        tensors["ubx_owner_weights"] = handle.ubx_owner_weights
                    if group4_fast:
                        tensors.pop("ubx_source_plan")
                        tensors["ubx_group4_source_plan"] = handle.ubx_group4_source_plan
                        tensors["ubx_group4_owner_weights"] = handle.ubx_group4_owner_weights
                    retained = (*tensors.values(), *biases, handle)
                    runtime.notify_inflight = retained
                    for value in (*tensors.values(), *biases):
                        if not isinstance(value, torch.Tensor):
                            raise ValueError("UBX EP16 Combine handle is missing a required metadata tensor")
                        value.record_stream(runtime.stream)
                    launch = (native.combine_ep16_group4_fast_ubx if group4_fast else
                              native.combine_ep16_plane8_ubx if plane8 else
                              native.combine_ep16_direct_ubx if direct else native.combine_ep16_ubx)
                    if group4_fast:
                        tensors["ubx_group4_sameplane"] = sameplane
                    launch(
                        runtime.native, tensors, b, h, k, e,
                        handle.num_max_tokens_per_rank, capacity_rows, dtype, combine_mode,
                        runtime.stream.npu_stream
                    )
                    for value in biases:
                        output.add_(value)
                    event = EventOverlap._from_resources(EventHandle(), retained)
                if not async_with_compute_stream:
                    event.current_stream_wait()
                runtime.notify_inflight = None
                return output, None, event
            except Exception:
                runtime.notify_failed = True
                raise

    key = (runtime.world_size, b, h, k, e, dtype, handle.num_max_tokens_per_rank, cores)
    with runtime.notify_lock:
        if runtime.notify_failed:
            raise RuntimeError("A previous communication launch failed; restart the distributed job")
        producer = previous_event if previous_event is not None else EventHandle()
        output = None if allocate_on_comm_stream else torch.empty((b, h), dtype=x.dtype, device=x.device)
        try:
            with npu.stream(runtime.stream):
                producer.current_stream_wait()
                # This kernel fuses reduction and output. An epilogue dependency
                # therefore precedes the whole kernel, rather than a second launch.
                if previous_event_before_epilogue is not None:
                    previous_event_before_epilogue.current_stream_wait()
                cached = getattr(handle, "_ubx_combine_tiling", None)
                if cached is None or cached[0] != key:
                    tiling = native.low_latency_combine_tiling(*key[:-1], rdma=True)
                    cached = (key, buffer._upload_low_latency(tiling, x.device))
                    handle._ubx_combine_tiling = cached
                if output is None:
                    output = torch.empty((b, h), dtype=x.dtype, device=x.device)
                tensors = {
                    "input": x,
                    "output": output,
                    "destination_index": handle.destination_index,
                    "send_counts": handle.send_counts,
                    "source_weights": handle.source_weights,
                    "token_type": handle.token_type,
                    "relay_read_index": handle.relay_read_index,
                    "source_mask": handle.source_mask,
                    "comm_args": runtime.low_latency_comm_args,
                    "tiling": cached[1],
                }
                retained = (*tensors.values(), *biases, handle)
                runtime.notify_inflight = retained
                for value in (*tensors.values(), *biases):
                    if not isinstance(value, torch.Tensor):
                        raise ValueError("LL handle is missing a required tensor")
                    value.record_stream(runtime.stream)
                native.combine_low_latency(
                    runtime.native, tensors, b, h, k, e, handle.num_max_tokens_per_rank, dtype,
                    runtime.stream.npu_stream
                )
                for value in biases:
                    output.add_(value)
                event = EventOverlap._from_resources(EventHandle(), retained)
            if not async_with_compute_stream:
                event.current_stream_wait(release_handle=True)
            runtime.notify_inflight = None
            return output, None, event
        except Exception:
            runtime.notify_failed = True
            raise
