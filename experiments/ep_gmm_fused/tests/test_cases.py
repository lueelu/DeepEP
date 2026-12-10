"""CPU tests for replayable expert-boundary and opt-in large-EP cases."""

import pytest

from .framework.cases import CaseSpec, generate, load_cases, save_cases
from .large_ep_cases import boundary_cases


@pytest.mark.parametrize("operator", ["alltoallv_gmm", "gmm_alltoallv", "composition"])
@pytest.mark.parametrize("experts", [32, 33, 63, 64])
def test_supported_expert_boundary_replays(tmp_path, operator, experts):
    case = CaseSpec(operator=operator, local_experts=experts)
    manifest = tmp_path / "cases.json"
    save_cases(manifest, [case])
    assert load_cases(manifest) == [case]
    assert load_cases(manifest)[0].case_id == case.case_id


@pytest.mark.parametrize("operator", ["alltoallv_gmm", "gmm_alltoallv", "composition"])
def test_expert_rejection_boundary(operator):
    with pytest.raises(ValueError, match="at most 64"):
        CaseSpec(operator=operator, local_experts=65)
    case = CaseSpec(operator=operator, local_experts=65, expected_error="experts")
    assert case.expected_error == "experts"


def test_nightly_expert_oracle_matches_supported_range():
    cases = generate("nightly", random_count=0)
    for operator in ("alltoallv_gmm", "gmm_alltoallv"):
        rejected = [c.local_experts for c in cases if c.operator == operator and c.expected_error == "experts"]
        assert rejected == [65]
        for ep in (1, 2, 4, 8):
            supported = {
                c.local_experts for c in cases if c.operator == operator and c.ep_size == ep and not c.expected_error
            }
            assert {32, 33, 63, 64} <= supported


@pytest.mark.parametrize("ep", [16, 32, 64, 128])
def test_opt_in_large_ep_manifest(tmp_path, ep):
    cases = boundary_cases(ep)
    manifest = tmp_path / "large_ep.json"
    save_cases(manifest, cases)
    assert load_cases(manifest) == cases  # Also rejects duplicate case IDs.
    assert len(cases) == 18
    assert {c.ep_size for c in cases} == {ep}
    assert {c.local_experts for c in cases} == {32, 33, 63, 64}
    assert {c.route for c in cases} == {"balanced", "empty_experts", "random", "hot_expert"}
    for rows in (255, 256, 257):
        assert {(c.operator, c.export) for c in cases if c.m == rows} == {
            ("alltoallv_gmm", False),
            ("alltoallv_gmm", True),
            ("gmm_alltoallv", False),
            ("composition", False),
        }
    assert all(c.expected_error is None and c.tiling is None for c in cases)


def test_large_ep_manifest_rejects_small_world():
    with pytest.raises(ValueError, match="EP16/32/64/128"):
        boundary_cases(8)
