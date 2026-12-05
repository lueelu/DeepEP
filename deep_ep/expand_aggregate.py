"""Local expert-layout operators on the caller's current NPU stream.

No Buffer, process group, SHMEM initialization, or implicit cross-stream wait.
The installed native libraries are still required. Callers own stream ordering.
"""

from __future__ import annotations


def load_native_module():
    # Importing the public functions must remain possible without Torch/CANN.
    from .backends.direct._native import load_native_module as load

    return load()


def _validate_num_sms(num_sms):
    if isinstance(num_sms, bool) or not isinstance(num_sms, int):
        raise TypeError("num_sms must be an integer")
    if num_sms < 0 or num_sms % 2:
        raise ValueError("num_sms must be zero or a positive even count")


def expand(
    x,
    topk_idx=None,
    num_tokens_per_expert=None,
    *,
    topk_weights=None,
    expert_alignment=None,
    handle=None,
    num_sms=0,
):
    """Return (expert-major x, route weights, layout) on the current stream.

    ``topk_idx`` contains local expert IDs (invalid slots use -1). Counts are
    host integers giving each expert's alignment-padded capacity; no device
    count readback is performed. Padding contents are unspecified. ``x`` may
    also be (payload, scales). Zero num_sms uses all supported device AIVs.

    Reuse ``handle`` only for identical token order/routes; omit topk_idx and
    counts then. The layout holds tensors only, with no Buffer/stream ownership.
    Cross-stream producers must be waited for before calling this function.
    """
    from .backends.direct.expand import ExpandHandle

    _validate_num_sms(num_sms)
    if isinstance(x, tuple):
        if len(x) != 2:
            raise ValueError("x tuple must contain payload and scales")
        payload, scales = x
    else:
        payload, scales = x, None
    if handle is None:
        if topk_idx is None or num_tokens_per_expert is None:
            raise ValueError("fresh expand requires topk_idx and num_tokens_per_expert")
        alignment = 1 if expert_alignment is None else expert_alignment
        if isinstance(alignment, bool) or not isinstance(alignment, int) or alignment < 1:
            raise ValueError("expert_alignment must be a positive integer")
        counts = list(num_tokens_per_expert)
        if not counts or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 or n % alignment for n in counts):
            raise ValueError("expert counts must be nonnegative host integers aligned to expert_alignment")
        offsets = actual_counts = mapping = None
        cached_rows = 0
    else:
        if not isinstance(handle, ExpandHandle):
            raise TypeError("handle must be an ExpandHandle")
        if topk_idx is not None or num_tokens_per_expert is not None:
            raise ValueError("cached expand reuses handle routes; omit topk_idx and counts")
        if int(payload.size(0)) != handle.num_recv_tokens:
            raise ValueError("cached expand row count must match handle")
        if expert_alignment is not None and expert_alignment != handle.expert_alignment:
            raise ValueError("cached expert_alignment must match handle")
        alignment = handle.expert_alignment
        counts = []
        offsets, actual_counts, mapping = (
            handle.expert_offsets,
            handle.actual_expert_counts,
            handle.recv_to_expanded_idx,
        )
        cached_rows = handle.num_expanded_tokens
    result = load_native_module().local_expand(
        payload,
        scales,
        topk_idx,
        topk_weights,
        counts,
        alignment,
        cached_rows,
        offsets,
        actual_counts,
        mapping,
        num_sms,
    )
    output, output_scales, weights, offsets, actual_counts, mapping = result
    if handle is None:
        handle = ExpandHandle(
            offsets, actual_counts, mapping, counts, int(payload.size(0)), sum(counts), int(topk_idx.size(1)), alignment
        )
    return (output, output_scales) if scales is not None else output, weights, handle


def aggregate(x, recv_to_expanded_idx=None, *, handle=None, topk_weights=None, expanded_values=None, num_sms=0):
    """Return (contiguous token-major payload, optional per-route values).

    Supply an int32 [tokens, topk] mapping, or the layout returned by expand.
    Mapping entries are expert-output row IDs; -1 denotes an absent route.
    topk_weights, when supplied, multiply payload contributions. expanded_values
    are gathered separately and never multiply payload. Single unweighted rows
    are copied bitwise; multi-contribution rows use ordered FP32 accumulation.
    Every output row is materialized, including zeros for empty routes.
    """
    from .backends.direct.expand import ExpandHandle

    _validate_num_sms(num_sms)
    if handle is not None:
        if not isinstance(handle, ExpandHandle):
            raise TypeError("handle must be an ExpandHandle")
        if recv_to_expanded_idx is not None:
            raise ValueError("provide either mapping or handle, not both")
        if int(x.size(0)) != handle.num_expanded_tokens:
            raise ValueError("aggregate input row count must match handle")
        recv_to_expanded_idx = handle.recv_to_expanded_idx
    if recv_to_expanded_idx is None:
        raise ValueError("aggregate requires recv_to_expanded_idx or handle")
    return load_native_module().local_aggregate(x, topk_weights, expanded_values, recv_to_expanded_idx, num_sms)
