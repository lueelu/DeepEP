"""Build the first-hit delivery ABI and a separate hierarchical BF16 reference for tests."""
from copy import copy


def plan(routes, experts, rank):
    """Return expert-major (row metadata, owner weights) and the local source plan."""
    per_rank = experts // 16
    bins = [[] for _ in range(per_rank)]
    source_plan = []
    for s, tokens in enumerate(routes):
        for t, selected in enumerate(tokens):
            groups = [[] for _ in range(4)]
            valid = [e for e in selected if e >= 0]
            if len(selected) != 8 or len(set(valid)) != len(valid) or any(e >= experts for e in valid):
                raise ValueError("Delivery requires K8 and unique valid experts per token")
            for k, e in enumerate(selected):
                if e >= 0:
                    groups[e // per_rank // 4].append(k)
            expected = partial = 0
            for group, slots in enumerate(groups):
                if not slots:
                    continue
                mask = sum(1 << k for k in slots)
                anchor = slots[0]
                reduce = group != s // 4 and len(slots) > 1
                expected |= 1 << anchor if reduce else mask
                if reduce:
                    partial |= 1 << anchor
                for k in slots:
                    e = selected[k]
                    if e // per_rank != rank:
                        continue
                    owner = reduce and k == anchor
                    word = mask
                    if reduce:
                        word |= (anchor << 8) | ((selected[anchor] // per_rank) << 11) | (int(owner) << 15)
                    bins[e % per_rank].append((s, t, k, e, word, owner))
            if s == rank:
                source_plan.append(expected | (partial << 8))
    return bins, source_plan


def weights(torch, sources, tokens):
    # Signed, exactly representable and different across source, token and slot.
    return (((sources[:, None] * 7 + tokens[:, None] * 3 + torch.arange(8) * 5) % 23) - 11).float() / 32


def make_fixture(torch, reference, template, routes, rank, hidden, experts, capacity):
    bs = len(routes[rank])
    bins, source_plan = plan(routes, experts, rank)
    records = [r for group in bins for r in group]
    n = len(records)
    meta = torch.zeros((n, 8), dtype=torch.int32)
    owner_weights = torch.full((n, 8), float('nan'), dtype=torch.float32)
    expert = torch.empty((n, hidden), dtype=torch.bfloat16)
    # Bound temporary host storage even when every row lands on the same rank.
    for start in range(0, n, 256):
        block = records[start:start + 256]
        s, t, k, e, word, owner = map(torch.tensor, zip(*block))
        coeff = weights(torch, s, t)
        rows = meta[start:start + len(block)]
        rows[:, 0], rows[:, 1], rows[:, 2] = s, t, k
        rows[:, 3] = coeff[torch.arange(len(k)), k].contiguous().view(torch.int32)
        rows[:, 4], rows[:, 5] = e, word
        owner_weights[start:start + len(block)][owner] = coeff[owner]
        x = reference.payload(s, t, hidden, torch.bfloat16).float()
        expert[start:start + len(block)] = x * ((e[:, None] % 4 + 1) / 4) + (e[:, None] % 3 - 1) / 8

    h = copy(template)
    h.num_tokens, h.num_topk, h.hidden, h.num_experts = bs, 8, hidden, experts
    h.num_expanded_tokens, h.num_max_tokens_per_rank = n, capacity
    h.ubx_capacity_rows, h.ubx_group4_sameplane, h.ubx_combine_meta_version = n, 0, 1
    h.ubx_row_meta, h.ubx_group4_owner_weights = meta.npu(), owner_weights.npu()
    h.ubx_group4_source_plan = torch.tensor(source_plan, dtype=torch.int32).npu()
    w = weights(torch, torch.full((bs,), rank), torch.arange(bs))
    h.ubx_direct_weights = w.npu()
    prefix = reference.expected_send_counts([[(r[0], r[1]) for r in group] for group in bins], 16)
    h.send_counts = torch.tensor(prefix, dtype=torch.int32).npu()
    for name in ('token_type', 'source_mask', 'source_weights', 'destination_index', 'relay_read_index'):
        setattr(h, name, None)
    return expert.npu(), h, reference_output(torch, reference, routes[rank], rank, hidden, experts, w)


def reference_output(torch, reference, tokens, rank, hidden, experts, w):
    # Independent of emitted words, inbox ordinals and the device owner table.
    bs = len(tokens)
    x = reference.payload([rank] * bs, range(bs), hidden, torch.bfloat16).float()
    out = torch.zeros_like(x)
    for t, choices in enumerate(tokens):
        groups = {}
        for k, e in enumerate(choices):
            if e >= 0:
                group = e // (experts // 16) // 4
                key = (group, k if group == rank // 4 else -1)
                groups.setdefault(key, []).append((k, e))
        # Insertion order is the lowest TopK slot of each final contribution.
        for slots in groups.values():
            subtotal = torch.zeros_like(x[t])
            for k, e in slots:
                value = (x[t] * ((e % 4 + 1) / 4) + (e % 3 - 1) / 8).bfloat16().float()
                subtotal += value * w[t, k]
            out[t] += subtotal.bfloat16().float() if len(slots) > 1 else subtotal
    return out.bfloat16()


def replay_fixture(torch, reference, template, args, routes, rank, digest):
    bs = len(routes[rank])
    record = torch.load(args.group4_records / f'bs-{bs}-rank-{rank}.pt', map_location='cpu', weights_only=True)
    identity = (rank, bs, args.hidden, args.topk, args.experts, digest)
    if tuple(record[k] for k in ('rank', 'bs', 'hidden', 'topk', 'experts', 'route_sha256')) != identity:
        raise ValueError("Recorded Dispatch inputs differ from this benchmark")
    h = copy(template)
    expert = record['expert']
    if expert.dtype != torch.bfloat16 or tuple(expert.shape) != (int(record['send_counts'][-1]), args.hidden):
        raise ValueError("Invalid recorded dense expert output")
    h.num_tokens, h.num_topk, h.hidden, h.num_experts = bs, args.topk, args.hidden, args.experts
    h.num_expanded_tokens, h.num_max_tokens_per_rank = expert.shape[0], args.capacity
    h.ubx_combine_meta_version, h.ubx_group4_sameplane = record['version'], record['sameplane']
    for name in ('send_counts', 'ubx_direct_weights', 'ubx_group4_source_plan',
                 'ubx_group4_owner_weights', 'ubx_row_meta'):
        setattr(h, name, record[name].npu())
    for name in ('token_type', 'source_mask', 'source_weights', 'destination_index', 'relay_read_index'):
        setattr(h, name, None)
    w = (torch.arange(1, 9).float() / 32).repeat(bs, 1)
    torch.testing.assert_close(record['ubx_direct_weights'], w, rtol=0, atol=0)
    return expert.npu(), h, reference_output(torch, reference, routes[rank], rank, args.hidden, args.experts, w)
