# Copyright (c) 2026
"""Offline reference for the opt38 A / token_in_dispatch contract.

This module is device-free and depends only on the Python standard library.
It reproduces, exactly, the input generator, row ordering, FIRST_HOP owner
rules and the 658080-byte six-table buffer described by the reproduction
spec.  The device kernel never calls this code; it is used to build inputs,
to compute expected outputs and to verify device results.
"""

from __future__ import annotations

import hashlib
import random
import struct

# ---------------------------------------------------------------------------
# Fixed geometry (spec section 2)
# ---------------------------------------------------------------------------
P = 32          # global ranks
R = 16          # ranks per host
B = 32          # tokens per rank
H = 3584        # FP8 features per token
K = 8           # top-k routes per token
E = 384         # global experts
L = 12          # local experts per rank

BASE_SEED = 20261014
HOT_MULTIPLIER_X2 = 2

SENTINEL = 0x7FFF7FFF
SCALE_WORD = 0x7F7F7F7F

SCALE_GROUPS = (H + 127) // 128          # 28
SCALE_BYTES = SCALE_GROUPS * 4           # 112
TOPK_BYTES = B * K * 4 + B * K * 4       # ids + weights = 2048
DENSE_BYTES = B * H + B * SCALE_BYTES    # 118272
PACKET_STRIDE = 4096
PACKET_SEND = H + SCALE_BYTES + 16       # 3712

MIRROR_BYTES = P * 2048                  # 65536
INBOX_BYTES = 2048
TOPK_REGION_BYTES = MIRROR_BYTES + INBOX_BYTES

T_BASE = 16 << 20
T_STRIDE = TOPK_REGION_BYTES             # 67584
V_BASE = 128 << 20
V_STRIDE = DENSE_BYTES                   # 118272
F_BASE = 256 << 20
F_STRIDE = 32 << 20

SENDER_CACHE_OFFSET = 65536
COUNT_OFFSET = 132096
COUNT_STRIDE = 512
PACKET_OFFSET = 1048576
PACKET_SLOTS = P * B

# Six-table buffer offsets (spec section 17)
META_BYTES = 658080
META_DESCRIPTOR = 0
META_SEND_COUNTS = 32
META_TOKEN_TYPE = 1568
META_DESTINATION = 34336
META_RELAY = 132640
META_SOURCE_MASK = 656928
META_SOURCE_WEIGHTS = 657056
DESCRIPTOR_MAGIC = 0x434D4431
DESCRIPTOR_VERSION = 1

TYPE_LOCAL = 1
TYPE_FIRST_HOP = 2
TYPE_TERMINAL = 3

FP32_ONE_BITS = 0x3F800000


# ---------------------------------------------------------------------------
# Exact input generation
# ---------------------------------------------------------------------------
def rng_seed(seed_offset: int = 0, tokens: int = B) -> int:
    """Actual Python random seed used by the historical generator."""
    return BASE_SEED + seed_offset + tokens * 1000 + HOT_MULTIPLIER_X2


def generate_routes(world: int = P, tokens: int = B, topk: int = K, experts: int = E,
                    seed_offset: int = 0) -> list[list[list[int]]]:
    """Balanced-rank distinct round-robin generator (spec 5.1).

    Returns ``routes[source][token][k]`` with global expert ids.
    """
    if experts % world:
        raise ValueError("experts must be divisible by world")
    local = experts // world
    total = tokens * world
    quota = total * topk // world
    if quota * world != total * topk:
        raise ValueError("top-k distribution must divide evenly across ranks")
    rng = random.Random(rng_seed(seed_offset, tokens))
    remaining = [quota] * world
    occurrences = [0] * world
    flat = []
    for g in range(total):
        tokens_left = total - g
        chosen = [r for r in range(world) if remaining[r] == tokens_left]
        while len(chosen) < topk:
            candidates = [r for r in range(world) if remaining[r] > 0 and r not in chosen]
            weights = [remaining[r] for r in candidates]
            chosen.append(rng.choices(candidates, weights=weights, k=1)[0])
        rng.shuffle(chosen)
        row = [local * d + occurrences[d] % local for d in chosen]
        for d in chosen:
            remaining[d] -= 1
            occurrences[d] += 1
        flat.append(row)
    if any(remaining):
        raise AssertionError("quota not exhausted")
    return [flat[s * tokens:(s + 1) * tokens] for s in range(world)]


def fp8_e4m3_bits(value: int) -> int:
    """Exact E4M3 encoding for the small integers produced by the spec."""
    if value == 0:
        return 0
    sign = 0x80 if value < 0 else 0
    value = abs(value)
    exponent = 0
    while (1 << (exponent + 1)) <= value:
        exponent += 1
    mantissa = ((value - (1 << exponent)) << 3) >> exponent
    return sign | ((exponent + 7) << 3) | mantissa


def payload_bytes(source: int, token: int, hidden: int = H) -> bytes:
    """FP8 E4M3 payload with the four identity columns overwritten."""
    out = bytearray(hidden)
    for h in range(hidden):
        value = ((3 * source + 5 * token + h) % 17) - 8
        out[h] = fp8_e4m3_bits(value)
    out[0] = fp8_e4m3_bits(source // 16)
    out[1] = fp8_e4m3_bits(source % 16)
    out[2] = fp8_e4m3_bits(token // 16)
    out[3] = fp8_e4m3_bits(token % 16)
    return bytes(out)


def scale_words() -> list[int]:
    return [SCALE_WORD] * SCALE_GROUPS


def route_weight(source: int, token: int, k: int) -> float:
    return (((17 * source + 11 * token + 7 * k) % 31) + 1) / 32.0


def route_weight_bits(source: int, token: int, k: int) -> int:
    return struct.unpack("<I", struct.pack("<f", route_weight(source, token, k)))[0]


def topk_input_bytes(routes: list[list[list[int]]], source: int) -> bytes:
    words = []
    for token in range(B):
        words.extend(routes[source][token])
    for token in range(B):
        for k in range(K):
            words.append(route_weight_bits(source, token, k))
    return struct.pack("<%dI" % len(words), *words)


def dense_input_bytes(source: int) -> bytes:
    data = bytearray()
    for token in range(B):
        data += payload_bytes(source, token)
    for _ in range(B):
        data += struct.pack("<%di" % SCALE_GROUPS, *scale_words())
    return bytes(data)


# ---------------------------------------------------------------------------
# Local rows, q, prefix and six tables
# ---------------------------------------------------------------------------
def local_expert_range(rank: int) -> tuple[int, int]:
    return L * rank, L * (rank + 1)


def is_local(expert: int, rank: int) -> bool:
    return local_expert_range(rank)[0] <= expert < local_expert_range(rank)[1]


def rank_source_routes(routes: list[list[list[int]]], source: int, rank: int):
    """Routes of one source that land on ``rank`` in (token, k) order."""
    return [(t, k, routes[source][t][k]) for t in range(B) for k in range(K)
            if is_local(routes[source][t][k], rank)]


def source_counts(routes, source: int, rank: int) -> list[int]:
    counts = [0] * L
    base = L * rank
    for t in range(B):
        for k in range(K):
            expert = routes[source][t][k]
            if base <= expert < base + L:
                counts[expert - base] += 1
    return counts


def source_jobs(routes, source: int, rank: int):
    """Stable jobs with q: (token, k, local_expert, q)."""
    seen = [0] * L
    base = L * rank
    jobs = []
    for t in range(B):
        for k in range(K):
            expert = routes[source][t][k]
            if base <= expert < base + L:
                a = expert - base
                jobs.append((t, k, a, seen[a]))
                seen[a] += 1
    return jobs


def expert_totals(counts_by_source: list[list[int]]) -> list[int]:
    totals = [0] * L
    for counts in counts_by_source:
        for a in range(L):
            totals[a] += counts[a]
    return totals


def prefix_tables(counts_by_source, rank: int, source: int):
    """Return expert_total, expert_base and source_before for one source."""
    totals = expert_totals(counts_by_source)
    bases = []
    running = 0
    for a in range(L):
        bases.append(running)
        running += totals[a]
    before = [0] * L
    for a in range(L):
        before[a] = sum(counts_by_source[u][a] for u in range(source))
    return totals, bases, before


def send_counts(counts_by_source) -> list[int]:
    flat = 0
    out = []
    for a in range(L):
        for s in range(P):
            flat += counts_by_source[s][a]
            out.append(flat)
    return out


def token_remote_classification(experts, source: int):
    """For one token, classify each k and compute relay membership."""
    source_host = source // R
    remote = [k for k in range(K) if experts[k] // L // R != source_host]
    owner_k = remote[0] if len(remote) > 1 else None
    kinds = []
    ordinal = 0
    for k in range(K):
        if k not in remote:
            kinds.append(TYPE_LOCAL)
            continue
        if len(remote) <= 1:
            kinds.append(TYPE_LOCAL)
        elif k == owner_k:
            kinds.append(TYPE_FIRST_HOP)
        else:
            ordinal += 1
            kinds.append(TYPE_TERMINAL)
    members = [k for k in remote if k != owner_k] if owner_k is not None else []
    return kinds, owner_k, members


def member_q(routes, source: int, token: int, k: int) -> int:
    """Occurrence index of this (source, expert) before (token, k)."""
    expert = routes[source][token][k]
    count = 0
    for t in range(token):
        for kk in range(K):
            if routes[source][t][kk] == expert:
                count += 1
    for kk in range(k):
        if routes[source][token][kk] == expert:
            count += 1
    return count


def physical_slot(source: int, rank: int, a: int, q: int) -> int:
    return (((source + rank) % P) * L + a) * B + q


def owner_inbox_slot(source: int, token: int, ordinal: int) -> int:
    return (P * source + token) * K + ordinal


def rank_tables(routes, rank: int):
    """Build the complete six-table content for one target rank.

    Returns a dict with descriptor/send_counts/token_type/destination/relay
    and per-source mask/weights for the rank's own input source.
    """
    counts_by_source = [source_counts(routes, s, rank) for s in range(P)]
    totals = expert_totals(counts_by_source)
    bases = []
    running = 0
    for a in range(L):
        bases.append(running)
        running += totals[a]
    total_rows = running

    types = [None] * total_rows
    destinations = [None] * total_rows
    relays = [None] * total_rows
    identities = [None] * total_rows

    for source in range(P):
        jobs = source_jobs(routes, source, rank)
        before = [sum(counts_by_source[u][a] for u in range(source)) for a in range(L)]
        for t, k, a, q in jobs:
            row = bases[a] + before[a] + q
            expert = routes[source][t][k]
            kinds, owner_k, members = token_remote_classification(routes[source][t], source)
            kind = kinds[k]
            if kind == TYPE_TERMINAL:
                destinations[row] = (physical_slot(source, rank, a, q),
                                     routes[source][t][owner_k] // L,
                                     owner_inbox_slot(source, t, members.index(k) + 1))
                relays[row] = [(0, 0)] * K
            elif kind == TYPE_FIRST_HOP:
                destinations[row] = (source, t, k)
                pair = [(len(members), route_weight_bits(source, t, k))]
                for member_k in members:
                    member_expert = routes[source][t][member_k]
                    pair.append((member_expert | (member_q(routes, source, t, member_k) << 16),
                                 route_weight_bits(source, t, member_k)))
                pair.extend([(0, 0)] * (K - len(pair)))
                relays[row] = pair
            else:
                destinations[row] = (source, t, k)
                relays[row] = [(0, 0)] * K
            types[row] = kind
            identities[row] = (source, t, k, expert)

    # source_mask / source_weights for the rank's own input source
    source = rank
    masks = [0] * B
    weights = [route_weight(source, t, k) for t in range(B) for k in range(K)]
    for t in range(B):
        kinds, owner_k, members = token_remote_classification(routes[source][t], source)
        for k in range(K):
            if kinds[k] != TYPE_TERMINAL:
                masks[t] |= 1 << k
    weights_bits = [struct.unpack("<I", struct.pack("<f", w))[0] for w in weights]
    for t in range(B):
        kinds, owner_k, members = token_remote_classification(routes[source][t], source)
        if owner_k is not None:
            weights_bits[t * K + owner_k] = FP32_ONE_BITS

    descriptor = [DESCRIPTOR_MAGIC, DESCRIPTOR_VERSION, total_rows, 0, P, B, K, E]
    return {
        "rank": rank,
        "counts": counts_by_source,
        "totals": totals,
        "total_rows": total_rows,
        "send_counts": send_counts(counts_by_source),
        "token_type": types,
        "destination": destinations,
        "relay": relays,
        "identities": identities,
        "source_mask": masks,
        "source_weights_bits": weights_bits,
        "descriptor": descriptor,
    }


def pack_tables(table) -> bytes:
    # The historical buffer is initialized to 0xA5 to detect missing writes;
    # only valid rows are overwritten, so capacity gaps keep 0xA5.
    out = bytearray([0xA5]) * META_BYTES
    out[META_DESCRIPTOR:META_DESCRIPTOR + 32] = struct.pack("<8I", *table["descriptor"])
    out[META_SEND_COUNTS:META_SEND_COUNTS + 1536] = struct.pack("<384i", *table["send_counts"])
    rows = table["total_rows"]
    for row in range(rows):
        struct.pack_into("<i", out, META_TOKEN_TYPE + row * 4, table["token_type"][row])
        struct.pack_into("<3i", out, META_DESTINATION + row * 12, *table["destination"][row])
        flat = []
        for pair in table["relay"][row]:
            flat.extend(pair)
        struct.pack_into("<16I", out, META_RELAY + row * 64, *flat)
    struct.pack_into("<32I", out, META_SOURCE_MASK, *table["source_mask"])
    struct.pack_into("<256I", out, META_SOURCE_WEIGHTS, *table["source_weights_bits"])
    return bytes(out)


def identity_bytes(table) -> bytes:
    words = []
    for identity in table["identities"]:
        words.extend(identity)
    return struct.pack("<%dI" % len(words), *words)


def output_bytes(routes, table) -> bytes:
    data = bytearray()
    for source, token, _k, _expert in table["identities"]:
        data += payload_bytes(source, token)
    return bytes(data)


def output_scales_bytes(table) -> bytes:
    return struct.pack("<%di" % (table["total_rows"] * SCALE_GROUPS),
                       *([SCALE_WORD] * (table["total_rows"] * SCALE_GROUPS)))


# ---------------------------------------------------------------------------
# Six-table driven weighted consumption chain (spec 24.3)
# ---------------------------------------------------------------------------
def route_result(expert: int, k: int, source: int, token: int):
    return (float(expert + 1), float(k + 1), float(P * source + token + 1))


def consumption_chain(tables: dict[int, dict], routes) -> dict:
    """Run the terminal -> owner -> source weighted chain on actual tables."""
    inbox = {}
    returns = {}
    stats = {"rows": 0, TYPE_LOCAL: 0, TYPE_FIRST_HOP: 0, TYPE_TERMINAL: 0}

    for rank, table in tables.items():
        for row, (source, token, k, expert) in enumerate(table["identities"]):
            stats["rows"] += 1
            kind = table["token_type"][row]
            stats[kind] += 1
            destination = table["destination"][row]
            result = route_result(expert, k, source, token)
            if kind == TYPE_TERMINAL:
                slot, owner_rank, owner_slot = destination
                key = (owner_rank, owner_slot)
                if key in inbox:
                    raise AssertionError("duplicate terminal inbox key %r" % (key,))
                inbox[key] = (rank, slot, result)
            else:
                key = (source, token, k)
                if key in returns:
                    raise AssertionError("duplicate return slot %r" % (key,))
                returns[key] = result

    # First hop merges members using relay pair 0..member_count.
    first_hop_rows = 0
    for rank, table in tables.items():
        for row, (source, token, k, expert) in enumerate(table["identities"]):
            if table["token_type"][row] != TYPE_FIRST_HOP:
                continue
            first_hop_rows += 1
            pair = table["relay"][row]
            member_count, owner_bits = pair[0]
            own_weight = struct.unpack("<f", struct.pack("<I", owner_bits))[0]
            aggregate = [value * own_weight for value in returns[(source, token, k)]]
            for ordinal in range(1, member_count + 1):
                packed, weight_bits = pair[ordinal]
                member_expert = packed & 0xFFFF
                member_occurrence = packed >> 16
                member_rank = member_expert // L
                member_a = member_expert % L
                slot = physical_slot(source, member_rank, member_a, member_occurrence)
                owner_slot = owner_inbox_slot(source, token, ordinal)
                owner_rank = expert // L
                key = (owner_rank, owner_slot)
                if key not in inbox:
                    raise AssertionError("missing terminal inbox %r" % (key,))
                actual_rank, actual_slot, member_result = inbox.pop(key)
                if actual_rank != member_rank or actual_slot != slot:
                    raise AssertionError("terminal inverse mismatch %r: %r/%r" % (
                        key, (actual_rank, actual_slot), (member_rank, slot)))
                weight = struct.unpack("<f", struct.pack("<I", weight_bits))[0]
                for i in range(3):
                    aggregate[i] += member_result[i] * weight
            returns[(source, token, k)] = aggregate

    if inbox:
        raise AssertionError("unconsumed terminal entries: %d" % len(inbox))

    max_error = 0.0
    checked_tokens = 0
    for rank, table in tables.items():
        # Source weights / mask are per rank's own source input.
        source = rank
        masks = table["source_mask"]
        weights = [struct.unpack("<f", struct.pack("<I", bits))[0]
                   for bits in table["source_weights_bits"]]
        for token in range(B):
            mask = masks[token]
            total = [0.0, 0.0, 0.0]
            reference = [0.0, 0.0, 0.0]
            for k in range(K):
                expert = routes[source][token][k]
                direct = route_result(expert, k, source, token)
                for i in range(3):
                    reference[i] += direct[i] * route_weight(source, token, k)
                if not (mask & (1 << k)):
                    continue
                if (source, token, k) not in returns:
                    raise AssertionError("missing return slot %r" % ((source, token, k),))
                value = returns[(source, token, k)]
                for i in range(3):
                    total[i] += value[i] * weights[token * K + k]
            for i in range(3):
                max_error = max(max_error, abs(total[i] - reference[i]))
            checked_tokens += 1

    stats["inverse"] = stats[TYPE_TERMINAL]
    stats["source_tokens"] = checked_tokens
    stats["first_hop_rows"] = first_hop_rows
    stats["max_error"] = max_error
    return stats


def unpack_tables(meta: bytes, identities: bytes) -> dict:
    """Parse an actual device six-table buffer back into the reference dict."""
    if len(meta) != META_BYTES:
        raise ValueError("six-table buffer must be 658080 bytes")
    descriptor = list(struct.unpack_from("<8I", meta, META_DESCRIPTOR))
    rows = descriptor[2]
    if 0 <= rows <= 8192:
        pass
    else:
        raise ValueError("invalid descriptor row count")
    send = list(struct.unpack_from("<384i", meta, META_SEND_COUNTS))
    types = [struct.unpack_from("<i", meta, META_TOKEN_TYPE + row * 4)[0] for row in range(rows)]
    destination = [struct.unpack_from("<3i", meta, META_DESTINATION + row * 12) for row in range(rows)]
    relay = []
    for row in range(rows):
        flat = struct.unpack_from("<16I", meta, META_RELAY + row * 64)
        relay.append([(flat[i * 2], flat[i * 2 + 1]) for i in range(8)])
    masks = list(struct.unpack_from("<32I", meta, META_SOURCE_MASK))
    weights = list(struct.unpack_from("<256I", meta, META_SOURCE_WEIGHTS))
    if len(identities) < rows * 16:
        raise ValueError("identity buffer does not match descriptor rows")
    identity_rows = [struct.unpack_from("<4i", identities, row * 16) for row in range(rows)]
    return {
        "total_rows": rows,
        "descriptor": descriptor,
        "send_counts": send,
        "token_type": types,
        "destination": destination,
        "relay": relay,
        "source_mask": masks,
        "source_weights_bits": weights,
        "identities": identity_rows,
    }


def verify_rank(routes, rank: int, artifacts: dict, check_payload: bool = True) -> list[str]:
    """Compare one rank's actual artifacts with the offline reference."""
    errors = []
    table = rank_tables(routes, rank)
    expected_meta = pack_tables(table)
    if artifacts["metadata"] != expected_meta:
        errors.append("metadata")
        actual = unpack_tables(artifacts["metadata"], artifacts["identities"])
        for field in ("descriptor", "send_counts", "token_type", "destination", "relay",
                      "source_mask", "source_weights_bits"):
            if actual[field] != table[field]:
                errors.append("metadata." + field)
    rows = table["total_rows"]
    if artifacts["identities"][:rows * 16] != identity_bytes(table):
        errors.append("identities")
    if check_payload:
        if artifacts["output"][:rows * H] != output_bytes(routes, table):
            errors.append("output_fp8")
        if artifacts["output_scales"][:rows * SCALE_GROUPS * 4] != output_scales_bytes(table):
            errors.append("output_scales")
    expected_totals = struct.pack("<12q", *table["totals"])
    if artifacts["expert_totals"] != expected_totals:
        errors.append("expert_totals")
    return errors


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------
def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def input_fingerprints(routes) -> dict:
    topk = b"".join(struct.pack("<i", expert) for source in routes for token in source
                    for expert in token)
    table = rank_tables(routes, 0)
    return {
        "topk": sha256(topk),
        "rank0_identities": sha256(identity_bytes(table)),
        "rank0_output_fp8": sha256(output_bytes(routes, table)),
        "rank0_scales": sha256(output_scales_bytes(table)),
    }


EXPECTED_FINGERPRINTS = {
    "topk": "1d34362de90dfb407b168ed9b94042e8ebefeba41ec24993f1e53d6db5697a27",
    "rank0_identities": "d3e1a78af68b27028f2e5437e9874545a12fba413ed40a82a254d0b80d28bf3a",
    "rank0_output_fp8": "53a0011a2125bf332fe1e473a0837c8d7aea6a24e5cda1f086c9647043559ce3",
    "rank0_scales": "4be2f08ebdcbd89932a195cf52bd3cd135d256e38bde349b6eff105fc6828aeb",
}

EXPECTED_CONSUMPTION = {
    "rows": 8192,
    TYPE_LOCAL: 4119,
    TYPE_FIRST_HOP: 1004,
    TYPE_TERMINAL: 3069,
    "inverse": 3069,
    "source_tokens": 1024,
}
