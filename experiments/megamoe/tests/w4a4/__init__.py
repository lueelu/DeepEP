"""Flash cases with FP4 routed weights and an optional MXFP8 shared expert."""

import os
from pathlib import Path

EP = int(os.environ.get("DEEPEP_MEGAMOE_TEST_EP", "64"))
if not 2 <= EP <= 128:
    raise ValueError("DEEPEP_MEGAMOE_TEST_EP must be in [2,128]")
EXPERTS = tuple(e for e in (384, 448) if e % EP == 0 and e // EP <= 128)
if not EXPERTS:
    raise ValueError(f"Neither E384 nor E448 fits EP{EP} with equal shards of up to 128 experts")
BATCHES = (32, 64, 128, 256, 512, 1024)
SCENARIOS = {
    "A8W4-A8W8": ("a8w4", 1),
    "A4W4-A8W8": ("a4w4", 1),
    "A8W4-S0": ("a8w4", 0),
    "A4W4-S0": ("a4w4", 0),
}


def config_path(experts, shared=1):
    suffix = "" if shared else "_s0"
    return Path(__file__).with_name(f"flash_ep64_e{experts}{suffix}.json")
