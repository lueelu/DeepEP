"""Independent numerical/order and CPU lifetime contracts for plane8."""
import math
import random
import struct
import pytest
from tests.elastic.plane8_reference import BankCredits, TokenProtocol, bf16, combine, error_metrics, token_plan


def test_bf16_rne_against_nearest_even_bit_neighbors():
    rng = random.Random(10)
    for _ in range(3000):
        upper = rng.randrange(0x0080, 0x7f00)
        low = rng.randrange(65536)
        bits = upper * 65536 + low
        x = struct.unpack('<f', struct.pack('<I', bits))[0]
        chosen = upper + (low > 32768 or (low == 32768 and upper % 2))
        expected = struct.unpack('<f', struct.pack('<I', chosen << 16))[0]
        assert bf16(x) == expected and bf16(-x) == -expected
    assert math.isnan(bf16(math.nan)) and bf16(math.inf) == math.inf
    assert math.copysign(1, bf16(-0.0)) == -1


@pytest.mark.parametrize('opposite_count', range(9))
def test_counts_local_bypass_unique_packets_and_arrival_orders(opposite_count):
    ranks = [6, 6, 7, 10, 11, 14, 15, 2][:opposite_count] + [0] * (8 - opposite_count)
    experts = [rank * 24 + k for k, rank in enumerate(ranks)]
    for token in range(10):
        p = token_plan(0, token, experts)
        assert len(p['opposite']) == opposite_count
        if opposite_count < 2:
            assert p['owner'] is None and p['members'] == [] and p['expected'] == list(range(8))
        else:
            assert p['reducer'] in set(ranks[:opposite_count])
            assert p['owner'] == min(k for k in p['opposite'] if ranks[k] == p['reducer'])
            assert set(p['members']).isdisjoint(p['reducer_local'])
            assert set(p['members']) | set(p['reducer_local']) == set(p['opposite'])
        model = TokenProtocol(0, token, experts)
        for k in reversed(p['members']):
            model.member(k)
            with pytest.raises(ValueError):model.member(k)
        for k in reversed(p['expected']):
            if k != p['owner']:model.direct(k)
        if p['owner'] is not None:
            model.partial()
            with pytest.raises(ValueError):model.partial()
        assert model.done()


def test_fallback_fast_preference_and_same_card_multi_expert():
    for source in range(16):
        a, b = source ^ 2, source ^ 3
        experts = [a * 24, a * 24 + 1, b * 24, -1, -1, -1, -1, -1]
        assert [token_plan(source, t, experts)['reducer'] for t in range(2)] == sorted([a, b])
        far = source ^ 6
        experts[3] = far * 24
        for t in range(10):assert token_plan(source, t, experts)['reducer'] == far
    p = token_plan(0, 0, [144, 145, 146, -1, -1, -1, -1, -1])
    assert p['reducer_local'] == [0, 1, 2] and p['members'] == []
    m = TokenProtocol(0, 0, [144, 145, 146, -1, -1, -1, -1, -1])
    m.partial();assert m.done()


def test_ordered_bf16_partial_differs_from_fp32_and_invalid_tail_ignored():
    experts = [144, 168, 0, -1, 384, -1, -1, -1]
    rows = [[1.0], [1 / 256], [-1.0]] + [[math.nan]] * 9
    weights = [1.0, 1.0, 1.0] + [math.nan] * 5
    result = combine(0, 0, experts, rows, weights)
    # Opposite 1+1/256 ties to even BF16=1; direct -1 cancels partial.
    assert result['output'] == [0.0]
    assert result['fp32_golden'] == [1 / 256]
    assert result['bf16_golden'] != result['output']
    metrics = error_metrics(result['output'], result['fp32_golden'])
    assert metrics == dict(max_abs=1 / 256, max_relative_nonzero=1.0, cosine=0.0, normalized_l2=1.0)
    zero = combine(0, 0, [-1] * 8, [[math.nan]] * 128, [math.nan] * 8, width=4)
    assert zero['output'] == [0.0] * 4
    assert error_metrics(zero['output'], zero['fp32_golden'])['normalized_l2'] == 0


def test_signed_weights_order_and_member_readiness():
    experts = [144, 168, 240, 0, 24, -1, -1, -1]
    rows = [[2.0, -4.0], [2.0, 8.0], [0.5, 2.0], [1.0, 3.0], [-2.0, 1.0]] + [None] * 3
    weights = [-1.0, 1.0, 0.0, -0.5, 2.0, math.nan, math.nan, math.nan]
    for token in range(3):
        r = combine(0, token, experts, rows, weights)
        assert r['output'] == [-4.5, 12.5]
        model = TokenProtocol(0, token, experts)
        with pytest.raises(ValueError):model.partial()
        for k in r['plan']['members']:model.member(k)
        model.partial()
        for k in (3, 4):model.direct(k)
        assert model.done()


def test_two_bank_drained_ge_release_across_bs_changes():
    model = BankCredits()
    rng = random.Random(77)
    for generation in range(1, 21):
        model.begin(generation, 32 if generation % 3 else 128)
        ranks = list(range(16));rng.shuffle(ranks)
        with pytest.raises(RuntimeError):model.release(ranks[0], generation, drained=False)
        for rank in ranks[:-1]:model.release(rank, generation, drained=True)
        with pytest.raises(RuntimeError):model.begin(generation + 2, 128)
        model.release(ranks[-1], generation, drained=True)
    assert min(model.credits[0]) == 20 and min(model.credits[1]) == 19
    # Higher stamps satisfy older credit checks; never require equality.
    model.credits[1] = [25] * 16
    model.begin(21, 32)
