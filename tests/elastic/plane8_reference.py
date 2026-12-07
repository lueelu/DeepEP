"""Independent ordered plane8 numerical/protocol reference; standard library only.

Float operations are rounded individually to FP32, with BF16 RNE at input,
partial and output boundaries. This is an executable contract, not a hardware
memory model or an accuracy acceptance threshold.
"""
import math
import struct


def fp32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def bf16(x):
    bits = struct.unpack('<I', struct.pack('<f', fp32(x)))[0]
    if bits & 0x7f800000 == 0x7f800000:
        # Preserve infinity; ensure every FP32 NaN stays a BF16 NaN.
        upper = bits >> 16
        if bits & 0x7fffff:
            upper |= 0x40
    else:
        upper = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff
    return struct.unpack('<f', struct.pack('<I', upper << 16))[0]


def token_plan(source, token, experts):
    if not 0 <= source < 16 or len(experts) != 8:
        raise ValueError('requires EP16 and eight slots')
    valid = [k for k, expert in enumerate(experts) if 0 <= expert < 384]
    opposite = [k for k in valid if ((experts[k] // 24) ^ source) & 2]
    reducer = owner = None
    if len(opposite) >= 2:
        actual = sorted({experts[k] // 24 for k in opposite})
        preferred = [rank for rank in actual if rank // 4 != source // 4]
        choices = preferred or actual
        reducer = choices[token % len(choices)]
        owner = min(k for k in opposite if experts[k] // 24 == reducer)
    expected = [k for k in valid if owner is None or k not in opposite or k == owner]
    members = [k for k in opposite if owner is not None and experts[k] // 24 != reducer]
    local = [k for k in opposite if owner is not None and experts[k] // 24 == reducer]
    return dict(valid=valid, opposite=opposite, reducer=reducer, owner=owner,
                expected=expected, members=members, reducer_local=local)


def weighted_sum(rows, weights, keys, width):
    acc = [0.0] * width
    first = True
    for k in keys:
        product = [fp32(bf16(value) * fp32(weights[k])) for value in rows[k]]
        acc = product if first else [fp32(a + b) for a, b in zip(acc, product)]
        first = False
    return acc


def combine(source, token, experts, rows, weights, width=None):
    """Return ordered BF16 result, full FP32 golden, and observable packet plan.

    Invalid slots and capacity tails are never inspected. rows may therefore
    contain NaNs or None outside valid slots. Width is explicit for empty tokens.
    """
    plan = token_plan(source, token, experts)
    if len(weights) < 8 or len(rows) < 8:
        raise ValueError('requires eight logical slots')
    if width is None:
        if not plan['valid']:
            raise ValueError('empty token requires output width')
        width = len(rows[plan['valid'][0]])
    if any(len(rows[k]) != width for k in plan['valid']):
        raise ValueError('valid row widths differ')
    partial = None
    if plan['owner'] is not None:
        partial = [bf16(x) for x in weighted_sum(rows, weights, plan['opposite'], width)]
    final = [0.0] * width
    first = True
    for k in plan['expected']:
        value = partial if k == plan['owner'] else [fp32(bf16(x) * fp32(weights[k])) for x in rows[k]]
        final = list(value) if first else [fp32(a + b) for a, b in zip(final, value)]
        first = False
    golden = weighted_sum(rows, weights, plan['valid'], width)
    return dict(output=[bf16(x) for x in final], fp32_golden=golden,
                bf16_golden=[bf16(x) for x in golden], partial=partial, plan=plan)


def error_metrics(actual, golden):
    if len(actual) != len(golden):
        raise ValueError('vector lengths differ')
    if not all(math.isfinite(x) for x in [*actual, *golden]):
        raise ValueError('error metrics require finite valid results')
    delta = [a - g for a, g in zip(actual, golden)]
    relative = [abs(d / g) for d, g in zip(delta, golden) if g != 0]
    aa = sum(a * a for a in actual)
    gg = sum(g * g for g in golden)
    dd = sum(d * d for d in delta)
    cosine = sum(a * g for a, g in zip(actual, golden)) / math.sqrt(aa * gg) if aa and gg else (1.0 if not aa and not gg else 0.0)
    return dict(max_abs=max(map(abs, delta), default=0.0),
                max_relative_nonzero=max(relative, default=0.0),
                cosine=cosine, normalized_l2=math.sqrt(dd / gg) if gg else (0.0 if not dd else math.inf))


class TokenProtocol:
    """One token's unique member/final writers under arbitrary packet order."""
    def __init__(self, source, token, experts):
        self.plan = token_plan(source, token, experts)
        self.member_received = set()
        self.final_received = set()
        self.partial_sent = False

    def member(self, k):
        if k not in self.plan['members'] or k in self.member_received:
            raise ValueError('not a unique member writer')
        self.member_received.add(k)

    def direct(self, k):
        if k not in self.plan['expected'] or k == self.plan['owner'] or k in self.final_received:
            raise ValueError('not a unique direct writer')
        self.final_received.add(k)

    def partial(self):
        if self.plan['owner'] is None or self.partial_sent or self.member_received != set(self.plan['members']):
            raise ValueError('partial not ready or not unique')
        self.partial_sent = True
        self.final_received.add(self.plan['owner'])

    def done(self):
        return self.final_received == set(self.plan['expected'])


class BankCredits:
    """Whole-bank GE release. Drain is mandatory before publishing completion.

    Source generation N reuses only bank N&1 after every rank consumed N-2.
    Payload writers may change with routes or BS; credit is not route-specific.
    """
    def __init__(self, ranks=16):
        self.credits = [[0] * ranks for _ in range(2)]
        self.live = {}

    def begin(self, generation, bs):
        if generation <= 0 or bs not in (32, 64, 128):
            raise ValueError('invalid generation or BS')
        bank = generation & 1
        if generation > 2 and min(self.credits[bank]) < generation - 2:
            raise RuntimeError('bank still owned by prior consumers')
        if bank in self.live:
            raise RuntimeError('bank already live')
        self.live[bank] = generation

    def release(self, rank, generation, drained):
        bank = generation & 1
        if not drained:
            raise RuntimeError('payload/flag DMA must drain before credit')
        if self.live.get(bank) != generation:
            raise RuntimeError('release of non-live generation')
        self.credits[bank][rank] = max(self.credits[bank][rank], generation)
        if min(self.credits[bank]) >= generation:
            del self.live[bank]
