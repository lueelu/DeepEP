"""Generate opt-in accuracy manifests; never added to the default suites."""

import argparse
from dataclasses import replace

from .framework.cases import CaseSpec, save_cases


def boundary_cases(ep_size):
    if ep_size not in (16, 32, 64, 128):
        raise ValueError("large-EP cases require EP16/32/64/128")
    base = CaseSpec(ep_size=ep_size, local_experts=33, k=256, n=256, preallocate=True)
    cases = [
        replace(base, operator=operator, export=export, m=rows, route=route)
        for rows, route in ((255, "balanced"), (256, "empty_experts"), (257, "random"))
        for operator, export in (
            ("alltoallv_gmm", False),
            ("alltoallv_gmm", True),
            ("gmm_alltoallv", False),
            ("composition", False),
        )
    ]
    cases += [
        replace(base, operator=operator, local_experts=experts, m=257, route="hot_expert")
        for experts in (32, 63, 64)
        for operator in ("gmm_alltoallv", "composition")
    ]
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep-size", type=int, choices=(16, 32, 64, 128), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    save_cases(args.output, boundary_cases(args.ep_size))


if __name__ == "__main__":
    main()
