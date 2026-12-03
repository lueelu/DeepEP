"""CPU-only checks for the opt38 A reproduction contract.

These run without an NPU and lock the exact input fingerprints, the six-table
content, the FIRST_HOP owner rules and the weighted consumption chain.
"""

import struct

from deep_ep.utils import opt38a_reference as r


def test_input_fingerprints():
    routes = r.generate_routes()
    assert r.input_fingerprints(routes) == r.EXPECTED_FINGERPRINTS


def test_consumption_chain_counts():
    routes = r.generate_routes()
    tables = {rank: r.rank_tables(routes, rank) for rank in range(r.P)}
    stats = r.consumption_chain(tables, routes)
    for key, value in r.EXPECTED_CONSUMPTION.items():
        assert stats[key] == value, (key, stats[key], value)
    assert stats["max_error"] <= 1e-6


def test_six_table_roundtrip():
    routes = r.generate_routes()
    table = r.rank_tables(routes, 0)
    packed = r.pack_tables(table)
    parsed = r.unpack_tables(packed, r.identity_bytes(table))
    assert parsed["descriptor"] == table["descriptor"]
    assert parsed["send_counts"] == table["send_counts"]
    assert parsed["token_type"] == table["token_type"]
    assert parsed["destination"] == table["destination"]
    assert parsed["relay"] == table["relay"]
    assert parsed["source_mask"] == table["source_mask"]
    assert parsed["source_weights_bits"] == table["source_weights_bits"]


def test_section19_owner_example():
    experts = [12, 204, 36, 60, 240, 84, 313, 108]
    kinds, owner_k, members = r.token_remote_classification(experts, 2)
    assert owner_k == 1
    assert members == [4, 6]
    assert kinds == [r.TYPE_LOCAL, r.TYPE_FIRST_HOP, r.TYPE_LOCAL, r.TYPE_LOCAL,
                     r.TYPE_TERMINAL, r.TYPE_LOCAL, r.TYPE_TERMINAL, r.TYPE_LOCAL]
    assert r.physical_slot(2, 20, 0, 7) == 8455
    assert r.physical_slot(2, 26, 1, 2) == 10786
    assert r.owner_inbox_slot(2, 5, 1) == 553
    assert r.owner_inbox_slot(2, 5, 2) == 554
    assert (240 | (7 << 16)) == 458992
    assert (313 | (2 << 16)) == 131385
    # source_mask clears the two non-owner remote slots (k4, k6).
    mask = 0
    for k, kind in enumerate(kinds):
        if kind != r.TYPE_TERMINAL:
            mask |= 1 << k
    assert mask == 175
    assert r.route_weight_bits(2, 5, 1) == struct.unpack("<I", struct.pack("<f", 4 / 32))[0]


def test_dense_layout_and_packet_constants():
    assert r.DENSE_BYTES == 118272
    assert r.PACKET_SEND == 3712
    assert r.SCALE_GROUPS == 28
    data = r.dense_input_bytes(0)
    assert len(data) == r.DENSE_BYTES
    assert data[:4] == bytes([r.fp8_e4m3_bits(0), r.fp8_e4m3_bits(0),
                              r.fp8_e4m3_bits(0), r.fp8_e4m3_bits(0)])
    assert struct.unpack_from("<i", data, r.DENSE_BYTES - 4)[0] == r.SCALE_WORD
