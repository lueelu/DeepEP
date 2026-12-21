"""Host-side routing contract. No torch or NPU installation required."""

import pytest

from deep_ep_experimental.megamoe.validation import check_routing


def test_bf16_compact_routes():
    # MA pads a short top-k with (-1, 0) and masks all slots of padding tokens.
    check_routing(
        [[0, 1, 2, 3], [0, 3, -1, -1], [-1, -1, -1, -1], [-1, 2, -1, 0]],
        [[0.25] * 4, [0.75, 0.25, 0, 0], [0] * 4, [0.5, 0.25, 0.5, 0.75]],
        4,
        4,
        allow_dropped=True,
    )


@pytest.mark.parametrize(
    "ids,weights,error",
    [
        ([-1, 2, -1, 2], [0] * 4, "duplicate"),
        ([-2, 0, -1, -1], [0] * 4, "expert IDs"),
        ([4, -1, -1, -1], [0] * 4, "expert IDs"),
        ([-1, 0, 1, 2], [float("nan"), 0, 0, 0], "finite"),
        ([0, -1], [1, 0], "routing width"),
    ],
)
def test_bf16_dropped_slots_do_not_hide_invalid_input(ids, weights, error):
    with pytest.raises(ValueError, match=error):
        check_routing([ids], [weights], 4, 4, allow_dropped=True)


def test_bf16_drop_policy_does_not_relax_other_modes():
    ids = [[0, -1]]
    with pytest.raises(ValueError, match="expert IDs"):
        check_routing(ids, [[1, 0]], 4, 2)
    check_routing(ids, [[1, 0]], 4, 2, allow_invalid=True)
    with pytest.raises(ValueError, match="zero weight"):
        check_routing(ids, [[1, 0.5]], 4, 2, allow_invalid=True)
    check_routing(ids, [[1, 0.5]], 4, 2, allow_dropped=True)
