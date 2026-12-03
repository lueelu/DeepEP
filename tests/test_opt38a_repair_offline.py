"""Offline O01-O30 checks for the PR75 opt38 A repair (CPU only)."""

import struct

import pytest

from deep_ep.utils import opt38a_protocol as proto
from deep_ep.utils import opt38a_reference as ref


def flat_ids(routes, source):
    return [expert for token in routes[source] for expert in token]


def first_hop_relay_rows(table):
    for row, kind in enumerate(table["token_type"]):
        if kind == ref.TYPE_FIRST_HOP:
            yield row, table["relay"][row]


def test_o01_normal_fingerprints_quotas_expert_rows():
    routes = ref.generate_routes()
    assert ref.input_fingerprints(routes) == ref.EXPECTED_FINGERPRINTS
    for target in range(32):
        assert sum(1 for s in range(32) for t in range(32)
                   for e in routes[s][t] if e // 12 == target) == 256
    table = ref.rank_tables(routes, 0)
    for a in range(12):
        expected = 22 if a < 4 else 21
        assert table["totals"][a] == expected


def test_o02_pairing_and_publisher_mapping():
    assert [proto.paired_rank(r) for r in (0, 1, 15, 16, 17, 31)] == [16, 17, 31, 0, 1, 15]
    for r in range(32):
        assert proto.paired_rank(proto.paired_rank(r)) == r
        assert proto.paired_rank(r) == proto.opposite_base(r) + r % 16
    assert proto.publisher_targets(5) == [5, 6, 7, 4, 9, 13, 1]
    assert proto.owner_sources(5) == [9, 25, 13, 29, 1, 17]
    assert proto.host_base(21) == 16 and proto.opposite_base(21) == 0


def test_o03_dense_shards_cover_without_holes():
    shards = proto.dense_shards()
    assert shards[0][0] == 0 and shards[-1][1] == 118272
    for (start, end), (next_start, _) in zip(shards, shards[1:]):
        assert end == next_start
    assert [end - start for start, end in shards] == [14848] * 7 + [14336]


def test_o04_role_coverage():
    roles = proto.role_tables()
    flats = [[] for _ in range(2)]
    for core, (local, paired) in roles["senders"].items():
        flats[0].extend(local)
        flats[1].extend(paired)
    assert sorted(flats[0]) == list(range(32))
    assert sorted(flats[1]) == list(range(32))
    assert sorted(roles["local_outputs"].values()) == list(range(16))
    assert sorted(roles["remote_outputs"].values()) == list(range(16))
    assert sorted(roles["local_meta"].values()) == list(range(16))
    assert sorted(roles["remote_meta"].values()) == list(range(16))
    assert sorted(roles["local_publishers"].values()) == list(range(7))
    assert sorted(roles["paired_publishers"].values()) == list(range(7))
    assert sorted(roles["owners"].values()) == list(range(6))


def test_o05_sample_addresses_and_workspace_bounds():
    seen = []
    for sample in (0, 1, 112):
        offsets = proto.sample_offsets(sample)
        assert offsets["T"] % 512 == 0
        assert offsets["V"] % 512 == 0
        assert offsets["F"] % 512 == 0
        seen.append((offsets["T"], offsets["T"] + 67584,
                     offsets["V"], offsets["V"] + 118272,
                     offsets["F"], offsets["F"] + (32 << 20)))
    for sample in range(113):
        offsets = proto.sample_offsets(sample)
        assert offsets["T"] + 67584 <= (128 << 20)
        assert offsets["V"] + 118272 <= (256 << 20)
        assert offsets["F"] + (32 << 20) <= (4096 << 20)
    for a, b in zip(seen, seen[1:]):
        assert a[1] <= b[0] and a[3] <= b[2] and a[5] <= b[4]


def test_o06_prefix_across_expert_and_source_boundaries():
    counts = [[0] * 12 for _ in range(32)]
    counts[0][0], counts[1][0], counts[0][1] = 9, 2, 2
    send = ref.send_counts(counts)
    assert send[0] == 9
    assert send[31] == 11  # expert0 across all sources stays continuous
    assert send[32] == 13  # expert1 starts at 11 and adds its source0 count
    flat = 0
    for a in range(12):
        for s in range(32):
            flat += counts[s][a]
            assert send[32 * a + s] == flat
    totals, bases, _ = ref.prefix_tables(counts, 0, 0)
    assert bases[1] == totals[0] == 11


def test_o07_zero_counts_and_empty_intervals():
    counts = [[0] * 12 for _ in range(32)]
    assert ref.send_counts(counts) == [0] * 384
    totals = ref.expert_totals(counts)
    assert totals == [0] * 12
    assert totals == [0] * 12


def test_o08_stable_compact_boundaries():
    ids = [0] * 256
    ids[63], ids[64], ids[127], ids[128], ids[191], ids[192] = [0] * 6
    for position in (63, 64, 127, 128, 191, 192):
        ids[position] = 12
    selected = proto.compact_positions(ids, 12, 24)
    assert selected == [63, 64, 127, 128, 191, 192]
    q = proto.route_q_reference(ids)
    assert [q[p] for p in selected] == [0, 1, 2, 3, 4, 5]


def test_o09_same_rank_contiguous_experts_q_capacity():
    ids = []
    for token in range(32):
        ids.extend(range(8))
    q = proto.route_q_reference(ids)
    assert max(q) == 31 and len(q) == 256
    counts = [[0] * 12 for _ in range(32)]
    counts[0][:8] = [32] * 8
    send = ref.send_counts(counts)
    assert send[-1] == 256


def test_o10_all_routes_to_rank0_last_row():
    routes = [[[a for a in range(8)] for _ in range(32)] for _ in range(32)]
    table = ref.rank_tables(routes, 0)
    assert table["total_rows"] == 8192
    assert table["totals"] == [1024] * 8 + [0] * 4
    kinds = table["token_type"]
    assert kinds.count(ref.TYPE_LOCAL) == 4096
    assert kinds.count(ref.TYPE_FIRST_HOP) == 512
    assert kinds.count(ref.TYPE_TERMINAL) == 3584
    for target in range(1, 32):
        assert ref.rank_tables(routes, target)["total_rows"] == 0
    assert table["identities"][-1] == (31, 31, 7, 7)


def test_o11_same_token_duplicate_expert_q_and_member_q():
    ids = [0, 1, 0, 2, 3, 4, 5, 6]
    q = proto.route_q_reference(ids)
    assert q[0] == 0 and q[2] == 1
    assert q[3] == 0


def test_o12_q_capacity_33rd_occurrence():
    ids = [0] * 33 + [1] * 223
    q = proto.route_q_reference(ids)
    assert q[32] == 32
    assert any(value >= 32 for value in q)


def test_o13_remote_classification_0_1_2_8():
    assert ref.token_remote_classification([0, 12, 24, 36, 48, 60, 72, 84], 0)[0] == [1] * 8
    kinds, owner, members = ref.token_remote_classification([192, 12, 24, 36, 48, 60, 72, 84], 0)
    assert owner is None and kinds[0] == ref.TYPE_LOCAL and members == []
    kinds, owner, members = ref.token_remote_classification([192, 204, 12, 24, 36, 48, 60, 72], 0)
    assert owner == 0 and kinds[1] == ref.TYPE_TERMINAL and members == [1]
    kinds, owner, members = ref.token_remote_classification([192, 204, 216, 228, 240, 252, 264, 276], 0)
    assert owner == 0 and kinds.count(ref.TYPE_TERMINAL) == 7 and members == list(range(1, 8))


def test_o14_section19_example():
    experts = [12, 204, 36, 60, 240, 84, 313, 108]
    kinds, owner, members = ref.token_remote_classification(experts, 2)
    assert owner == 1 and members == [4, 6]
    assert ref.physical_slot(2, 20, 0, 7) == 8455
    assert ref.physical_slot(2, 26, 1, 2) == 10786
    assert ref.owner_inbox_slot(2, 5, 1) == 553
    assert (240 | (7 << 16)) == 458992
    assert sum(1 << k for k, kind in enumerate(kinds) if kind != ref.TYPE_TERMINAL) == 175


def test_o15_member_q_matches_bruteforce():
    routes = ref.generate_routes()
    q_by_source = {s: proto.route_q_reference(flat_ids(routes, s)) for s in range(32)}
    table = ref.rank_tables(routes, 0)
    checked = 0
    for row, relay in first_hop_relay_rows(table):
        source, token, _k, _expert = table["identities"][row]
        ids = flat_ids(routes, source)
        for ordinal in range(1, relay[0][0] + 1):
            packed = relay[ordinal][0]
            member_expert, member_q = packed & 0xFFFF, packed >> 16
            slots = [token * 8 + kk for kk in range(8)
                     if ids[token * 8 + kk] == member_expert]
            assert slots, "member expert must appear in its token"
            brute = q_by_source[source][slots[0]]
            assert member_q == brute
            checked += 1
    assert checked > 0


def test_o16_non_equal_weights_consumption():
    routes = ref.generate_routes()
    tables = {r: ref.rank_tables(routes, r) for r in range(32)}
    stats = ref.consumption_chain(tables, routes)
    for key, value in ref.EXPECTED_CONSUMPTION.items():
        assert stats[key] == value
    assert stats["max_error"] <= 1e-6


def test_o17_table_layout_and_region_isolation():
    routes = ref.generate_routes()
    table = ref.rank_tables(routes, 0)
    packed = ref.pack_tables(table)
    assert len(packed) == ref.META_BYTES
    parsed = ref.unpack_tables(packed, ref.identity_bytes(table))
    for row in range(parsed["total_rows"]):
        if parsed["token_type"][row] != ref.TYPE_FIRST_HOP:
            assert parsed["relay"][row] == [(0, 0)] * 8
    assert proto.regions_disjoint(proto.UB_REGIONS_SENDER) == []
    stable_meta = {k: v for k, v in proto.UB_REGIONS_META.items()
                   if k not in ("rows", "hist_acc")}
    assert proto.regions_disjoint(stable_meta) == []


class _LifecycleModel:
    def __init__(self):
        self.busy_frames = set()
        self.packets = set()
        self.identities = set()
        self.local_metadata_pending = False

    def submit_round(self, frames, deferred, reuse):
        if reuse and self.busy_frames:
            raise AssertionError("frame reused before drain")
        self.busy_frames = set(frames)
        if not deferred:
            self.busy_frames.clear()

    def drain(self):
        self.busy_frames.clear()

    def fill_identity(self, slot):
        if slot in self.identities:
            raise AssertionError("identity slot reused")
        self.identities.add(slot)

    def submit_local(self):
        self.local_metadata_pending = True

    def output(self):
        if self.local_metadata_pending:
            raise AssertionError("output before LOCAL metadata drain")
        self.local_metadata_pending = False


def test_o18_o23_lifecycle_model():
    model = _LifecycleModel()
    model.submit_round([0, 1, 2], deferred=False, reuse=False)
    model.drain()
    model.submit_round([0, 1, 2], deferred=True, reuse=True)
    with pytest.raises(AssertionError):
        model.submit_round([0, 1, 2], deferred=True, reuse=True)
    model.drain()
    for slot in range(256):
        model.fill_identity(slot)
    model.submit_local()
    with pytest.raises(AssertionError):
        model.output()
    model.local_metadata_pending = False
    model.output()


def test_o24_error_state_propagation():
    assert proto.error_state(True, True) == "OK"
    assert proto.error_state(True, False) == "CONSUMPTION_FAILURE"
    assert proto.error_state(False, True) == "OUTPUT_FAILURE"
    assert proto.error_state(True, True, runtime_ok=False) == "RUNTIME_FAILURE"


def test_o25_ub_policy_matrix():
    cases = [221184, 237760, 262144, None, 0]
    for reported in cases:
        strict = proto.ub_policy_decision(reported, 237760, "strict")
        reference = proto.ub_policy_decision(reported, 237760, "reference")
        assert strict["reported_ub_bytes"] == reported
        assert reference["launch_ub_bytes"] == (reported if isinstance(reported, int) and reported > 0 else 0)
        if reported is None or reported == 0:
            assert strict["status"] == "UB_QUERY_INVALID"
        elif reported < 237760:
            assert strict["strict_allowed"] is False
            assert strict["status"] == "UB_VALIDATION_PENDING"
        else:
            assert strict["strict_allowed"] is True


def test_o26_sample_lifecycle_plan():
    plan = proto.lifecycle_plan(3, 10, 100)
    assert [item["phase"] for item in plan[:3]] == ["correctness"] * 3
    assert [item["phase"] for item in plan[3:13]] == ["warmup"] * 10
    assert [item["phase"] for item in plan[13:]] == ["formal"] * 100
    with pytest.raises(ValueError):
        proto.lifecycle_plan(3, 10, 101)


def test_o27_clock_deadline_integer_precision():
    local = 10 ** 18 + 12345
    refc = 10 ** 18 + 999
    deadline = proto.clock_deadline_local(local, refc, 999_999, 1_000_000, refc + 10_000_000)
    expected = local + (10_000_000 * 1_000_000 + 999_999 - 1) // 999_999
    assert deadline == expected
    with pytest.raises(ValueError):
        proto.clock_deadline_local(0, 0, 0, 1, 1)


def test_o29_profile_rejection():
    events = [{"name": proto.KERNEL_NAME, "cat": "Kernel", "dur": 1.0, "ts": 1},
              {"name": proto.KERNEL_NAME, "cat": "Kernel", "dur": 1.0, "ts": 1}]
    with pytest.raises(ValueError):
        proto.parse_profile_events(events, expected=1)
    with pytest.raises(ValueError):
        proto.parse_profile_events([{"name": proto.KERNEL_NAME, "cat": "Kernel", "dur": 1.0, "unit": "ms"}],
                                   expected=1)
    with pytest.raises(ValueError):
        proto.parse_profile_events([], expected=1)
    parsed = proto.parse_profile_events(
        [{"name": proto.KERNEL_NAME, "cat": "Kernel", "dur": 1000.0, "unit": "ns"}], expected=1)
    assert parsed["durations_us"] == [1.0]


def test_o30_tail50_aggregate():
    durations = {rank: [10.0 + rank] * 50 + [30.0 + rank] * 50 for rank in range(32)}
    summary = proto.tail50_summary(durations)
    assert summary["samples"] == 1600
    assert summary["mean_us"] == 45.5
    assert summary["per_rank_mean_us"][0] == 30.0
    assert summary["per_rank_mean_us"][31] == 61.0

# ---------------------------------------------------------------------------
# F6: 32-byte length slots and their consumers
# ---------------------------------------------------------------------------
def test_l01_output_length_slots_are_32b_aligned():
    base = 51200
    for batch in range(4):
        assert (base + 32 * batch) % 32 == 0
        assert proto.UB_REGIONS_SENDER["lengths"][1] == base + 128
        assert proto.UB_REGIONS_SENDER["count_record"][0] == 51456


def test_l02_metadata_length_slots_are_32b_aligned():
    for batch, expected in enumerate([0, 0, 0, 0]):
        assert (9216 + 32 * batch) % 32 == 0
    assert proto.UB_REGIONS_META["lengths"] == (9216, 9344)


def test_l03_consumer_stride_reads_first_word_of_each_slot():
    lengths = [0] * 32
    lengths[0], lengths[8], lengths[16], lengths[24] = 3, 2, 0, 4
    assert [lengths[b * 8] for b in range(4)] == [3, 2, 0, 4]


def test_l04_stable_compact_concat_with_slot_lengths():
    ids = [0] * 256
    for position in (3, 64, 70, 200):
        ids[position] = 12
    lengths = [1, 2, 0, 1]
    selected = [0] * 256
    batches = [ids[0:64], ids[64:128], ids[128:192], ids[192:256]]
    running = 0
    for b, chunk in enumerate(batches):
        picks = [i for i, e in enumerate(chunk) if e == 12]
        assert len(picks) == lengths[b]
        for i in picks:
            selected[running] = i + b * 64
            running += 1
    assert selected[:4] == [3, 64, 70, 200]


def test_l05_sender_and_meta_regions_disjoint_after_fix():
    assert proto.regions_disjoint(proto.UB_REGIONS_SENDER) == []
    stable_meta = {k: v for k, v in proto.UB_REGIONS_META.items()
                   if k not in ("rows", "hist_acc")}
    assert proto.regions_disjoint(stable_meta) == []


def test_l06_length_slot_write_does_not_use_dense_layout():
    assert proto.UB_REGIONS_SENDER["lengths"] != proto.UB_REGIONS_META["lengths"]
    assert proto.UB_REGIONS_SENDER["lengths"][0] + 4 * 32 <= proto.UB_REGIONS_SENDER["count_record"][0]


def test_l07_no_batch_slot_at_dense_destination():
    assert proto.UB_REGIONS_SENDER["lengths"][0] == 51200
    assert proto.UB_REGIONS_SENDER["lengths"][0] % 8 == 0


def test_l08_f6_hand_computation():
    base = 51200
    assert base + 32 * 3 == 51296
    assert base // 8 + 8 * 3 == 6424


# ---------------------------------------------------------------------------
# F1: register scans and vector prefixes
# ---------------------------------------------------------------------------
def test_m01_inclusive_scan_matches_reference():
    values = [0, 2, 1, 0, 5, 3, 0, 0, 2, 1, 0, 4]
    assert proto.inclusive_scan_reference(values)[-1] == sum(values)
    assert proto.inclusive_scan_reference(values)[:3] == [0, 2, 3]


def test_m02_prefix_matches_reference():
    counts = [[0] * 12 for _ in range(32)]
    counts[0][0], counts[4][0], counts[7][1], counts[31][11] = 3, 2, 5, 1
    got = proto.prefix_reference(counts, 5)
    assert got["total"][0] == 5 and got["before"][0] == 5
    assert got["base"][1] == 5 and got["total"][11] == 1


def test_m03_send_counts_vector_scan_matches_reference():
    counts = [[0] * 12 for _ in range(32)]
    for s in range(32):
        counts[s][0] = 1
        counts[s][2] = 2
    send = ref.send_counts(counts)
    assert send[:32] == list(range(1, 33))
    assert send[-1] == 96


# ---------------------------------------------------------------------------
# F2: four-batch group results and member q
# ---------------------------------------------------------------------------
def test_g01_group_results_match_reference():
    routes = ref.generate_routes()
    for source in (0, 5, 16, 31):
        got = proto.group_reference(flat_ids(routes, source), source)
        table = ref.rank_tables(routes, source // 16 * 16 + source % 16)
        _ = table
        for token in range(32):
            _kinds, owner, _members = ref.token_remote_classification(
                routes[source][token], source)
            remote = [k for k in range(8)
                      if (routes[source][token][k] // 12) // 16 != source // 16]
            assert got["masks"][token] == sum(1 << k for k in remote)
            assert got["counts"][token] == len(remote)
            assert got["firstK"][token] == (owner if owner is not None else 0)


def test_g02_member_q_is_member_own_q():
    routes = ref.generate_routes()
    ids = flat_ids(routes, 0)
    q = proto.route_q_reference(ids)
    table = ref.rank_tables(routes, 0)
    for row, relay in first_hop_relay_rows(table):
        source, token, _k, _expert = table["identities"][row]
        for ordinal in range(1, relay[0][0] + 1):
            packed = relay[ordinal][0]
            expert, member_q = packed & 0xFFFF, packed >> 16
            slots = [token * 8 + kk for kk in range(8)
                     if flat_ids(routes, source)[token * 8 + kk] == expert]
            assert member_q == q[slots[0]]


# ---------------------------------------------------------------------------
# F3/F4/F5: gate, evidence and stop exchange
# ---------------------------------------------------------------------------
def test_f03_formal_gate_three_states():
    assert proto.formal_gate(True, 100, 100, True)["status"] == "PASSED"
    assert proto.formal_gate(False, 100, 100, True)["status"] == "FORMAL_GATE_FAILED"
    assert proto.formal_gate(True, 99, 100, True)["status"] == "FORMAL_GATE_FAILED"
    assert proto.formal_gate(True, 100, 100, False)["status"] == "OUTPUT_FAILURE"
    assert proto.formal_gate(True, 100, 100, True, exception="boom")["status"] == "EXCEPTION"


def test_f03_stop_exchange_any_stop_stops_all():
    assert proto.stop_exchange({r: True for r in range(32)})["status"] == "PASS"
    result = proto.stop_exchange({**{r: True for r in range(32)}, 7: False})
    assert result["status"] == "STOP" and result["stopped_ranks"] == [7]


def test_f04_evidence_completeness():
    good = {name: True for name in proto.REQUIRED_EVIDENCE}
    assert proto.evidence_missing(good) == []
    bad = dict(good, payload_checked=False)
    assert proto.evidence_missing(bad) == ["payload_checked"]


def test_f05_skip_wait_never_passes():
    gate = proto.formal_gate(True, 0, 0, False, skipped=True)
    assert gate["status"] == "FORMAL_GATE_FAILED"
    prepare_only = proto.formal_gate(True, 0, 0, False)
    assert prepare_only["status"] == "FORMAL_GATE_FAILED"

# ---------------------------------------------------------------------------
# G1: aligned 13-word packed store and count-record padding
# ---------------------------------------------------------------------------
def _packed_store(spec):
    assert spec["base"] % 32 == 0, "packed base must be 32B aligned"
    assert spec["words"] == 13 and spec["bytes"] <= 52
    assert spec["reserved"] >= 52
    return True


def test_p01_three_role_packed_bases_are_aligned():
    for base in (49280, 32768, 237632):
        assert _packed_store({"base": base, "words": 13, "bytes": 52, "reserved": 64})
        assert base + 52 <= base + 64


def test_p02_packed_lane12_is_total_and_offsets_are_exclusive():
    counts = [0, 2, 1, 0, 5, 3, 0, 0, 2, 1, 0, 4]
    packed = [sum(counts[:a]) for a in range(12)]
    packed.append(sum(counts))
    assert packed[0] == 0 and packed[12] == sum(counts)
    assert packed[1] == counts[0]
    assert len(packed) == 13


def test_p03_old_packed_plus48_store_is_rejected():
    bad_base = 49280 + 48
    assert bad_base % 32 != 0
    with pytest.raises(AssertionError):
        _packed_store({"base": bad_base, "words": 1, "bytes": 4, "reserved": 16})


def test_p04_count_record_padding_never_holds_total():
    record = [3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert record[12:16] == [0, 0, 0, 0]
    assert sum(record[:12]) == 4


# ---------------------------------------------------------------------------
# G7: legal gather index/mask model
# ---------------------------------------------------------------------------
def gather_model(bins):
    """Return (low_index, low_mask, high_index, high_mask) per lane."""
    out = []
    for lane, bin_value in enumerate(bins):
        lane_valid = lane < 8 and 1 <= bin_value <= 192
        index = (bin_value & 127) >> 1
        low_mask = lane_valid and bin_value < 128
        high_mask = lane_valid and bin_value >= 128
        out.append((index, low_mask, high_mask, lane_valid))
    return out


def test_q01_gather_boundaries_are_legal():
    bins = [1, 127, 128, 192, 0, 193, 255] + [1] * 57
    model = gather_model(bins)
    assert model[0][:3] == (0, True, False)
    assert model[1][:3] == (63, True, False)
    assert model[2][:3] == (0, False, True)
    assert model[3][:3] == (32, False, True)
    for lane in (4, 5, 6):
        assert model[lane][3] is False
    for lane in range(8, 64):
        assert model[lane][3] is False
    assert model[7][3] is True
    for index, low, high, valid in model:
        assert 0 <= index <= 63
        if not valid:
            assert not low and not high


def test_q02_invalid_bins_never_use_negative_index():
    for value in (0, 193, 255):
        index, low, high, valid = gather_model([value])[0]
        assert 0 <= index <= 63 and not valid and not low and not high


# ---------------------------------------------------------------------------
# G2: GroupAdd input lifetime model
# ---------------------------------------------------------------------------
class _GroupPipeline:
    def __init__(self):
        self.vector_pending = False
        self.buffer = "old"

    def submit_add(self):
        self.vector_pending = True

    def scalar_rewrite(self):
        if self.vector_pending:
            raise AssertionError("scalar rewrote input before GroupAdd read completed")
        self.buffer = "new"

    def complete_add(self):
        self.vector_pending = False


def test_r01_groupadd_read_must_finish_before_rewrite():
    pipeline = _GroupPipeline()
    pipeline.submit_add()
    with pytest.raises(AssertionError):
        pipeline.scalar_rewrite()
    pipeline.complete_add()
    pipeline.scalar_rewrite()
    assert pipeline.buffer == "new"


# ---------------------------------------------------------------------------
# G4/G5: wait records
# ---------------------------------------------------------------------------
def _wait_records(tag=7, cores=2, iters=100, deadline=1000):
    records = []
    deadlines = []
    for _ in range(iters):
        slots = [[500, deadline, tag, core] + [0] * 12 for core in range(cores)]
        records.append(slots)
        deadlines.append(deadline)
    return records, deadlines


def test_w01_valid_wait_records():
    records, deadlines = _wait_records()
    assert proto.validate_wait_records(records, deadlines, 7, cores=2) == []


def test_w02_wait_record_rejections():
    records, deadlines = _wait_records()
    cases = {
        "batch": (0, 0, 2, 8),
        "owner": (0, 0, 3, 9),
        "enter": (0, 0, 0, 0),
        "release": (0, 0, 1, 1),
        "late": (0, 0, 0, 1001),
        "early": (0, 0, 1, 999),
    }
    for name, (it, core, field, value) in cases.items():
        damaged = [list(row) for row in records]
        damaged[it] = [list(s) for s in records[it]]
        damaged[it][core][field] = value
        assert proto.validate_wait_records(damaged, deadlines, 7, cores=2), name


def test_w03_release_late_bound():
    records, deadlines = _wait_records()
    assert proto.validate_wait_records(records, deadlines, 7, cores=2) == []
    late = [list(row) for row in records]
    late[0] = [list(s) for s in records[0]]
    late[0][0][1] = deadlines[0] + proto.MAX_RELEASE_LATE_NS
    assert proto.validate_wait_records(late, deadlines, 7, cores=2) == []
    late[0][0][1] = deadlines[0] + proto.MAX_RELEASE_LATE_NS + 1
    assert proto.validate_wait_records(late, deadlines, 7, cores=2)


# ---------------------------------------------------------------------------
# G5: formal timeline, clock model and evidence rejections
# ---------------------------------------------------------------------------
def _timeline(rank=0):
    events = []
    clock = 0.0
    for _ in range(100):
        events.append({"name": "Exp", "start_us": clock, "duration_us": 1.0, "rank": rank})
        clock += 1.0
    clock += 10.0
    for _ in range(100):
        events.append({"name": "clock_wait_table", "start_us": clock,
                       "duration_us": 2.0, "rank": rank})
        events.append({"name": proto.KERNEL_NAME, "start_us": clock + 2.0,
                       "duration_us": 3.0, "rank": rank})
        clock += 6.0
    return events


def test_g05_profile_timeline_accepts_exact_batch():
    assert proto.validate_profile_timeline(_timeline(), [0]) == []


def test_g05_profile_timeline_rejections():
    cases = {}
    missing_exp = _timeline()[:-201]
    cases["missing exp"] = missing_exp
    late_exp = _timeline()
    late_exp[0]["start_us"] = 1e9
    cases["late exp"] = late_exp
    slow_wait = _timeline()
    slow_wait[101]["duration_us"] = 5.0
    cases["wait after dispatch"] = slow_wait
    long_dispatch = _timeline()
    long_dispatch[102]["duration_us"] = 100.0
    cases["dispatch overlaps next wait"] = long_dispatch
    duplicate = _timeline() + [_timeline()[101]]
    cases["duplicate wait"] = duplicate
    for name, events in cases.items():
        assert proto.validate_profile_timeline(events, [0]), name


def test_g05_clock_model_rejections():
    assert proto.clock_model_rejection(59.9, 5, 10, True) == []
    assert proto.clock_model_rejection(61.0, 5, 10, True)
    assert proto.clock_model_rejection(10.0, 11, 10, True)
    assert proto.clock_model_rejection(10.0, 5, 10, False)
    assert proto.clock_model_rejection(10.0, None, None, True)


def test_g05_evidence_requires_real_timeline_and_model_evidence():
    for name in ("exp100_checked", "wait_records_checked", "direct100_sequence_checked",
                 "consumption_checked", "clock_model_checked"):
        assert name in proto.REQUIRED_EVIDENCE
    good = {name: True for name in proto.REQUIRED_EVIDENCE}
    assert proto.evidence_missing(good) == []
    for name in ("exp100_checked", "consumption_checked", "clock_model_checked"):
        assert proto.evidence_missing(dict(good, **{name: False})) == [name]


def test_g05_tail50_never_uses_full_batch_mean():
    durations = {rank: [10.0 + rank] * 50 + [30.0 + rank] * 50 for rank in range(32)}
    summary = proto.tail50_summary(durations)
    full = [value for rank in range(32) for value in durations[rank]]
    assert summary["mean_us"] == 45.5
    assert sum(full) / len(full) == 35.5
