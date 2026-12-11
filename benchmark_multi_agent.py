"""Run the multi-agent scenario suite (A-E) and the scaling experiment (F).

Usage:
    python benchmark_multi_agent.py               # 5 timed repeats per scenario
    python benchmark_multi_agent.py --repeats 9
    python benchmark_multi_agent.py --skip-scaling

No Pygame. Outcomes are deterministic (verified across repeats); timings are
medians across repeats. Tick times are simulation compute only.
"""

from __future__ import annotations

import argparse
import platform
import sys

from gridworld.multi_agent_evaluation import (
    SCALING_COUNTS,
    format_results,
    format_scaling,
    run_repeated,
    scenario_random,
    standard_scenarios,
)
from gridworld.scheduling import SchedulingPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent simulation benchmark.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-ticks", type=int, default=2000)
    parser.add_argument("--skip-scaling", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    print(f"Python {platform.python_version()} on {platform.platform()}; "
          f"timings = median of {args.repeats} repeats; max_ticks = {args.max_ticks}.\n")

    rows = [
        run_repeated(s, policy, args.repeats, max_ticks=args.max_ticks)
        for s in standard_scenarios()
        for policy in SchedulingPolicy
    ]
    print("## Scenarios A-E\n")
    print(format_results(rows))

    if not args.skip_scaling:
        for size in (64, 100):
            for policy in SchedulingPolicy:
                scaling = [
                    run_repeated(scenario_random(n, size, seed=seed), policy, args.repeats,
                                 max_ticks=args.max_ticks)
                    for n in SCALING_COUNTS for seed in (1, 2, 3)
                ]
                rows.extend(scaling)
                print(f"\n## F scaling, {size}x{size}, 10% obstacles, seeds 1-3, {policy.value}\n")
                print(format_scaling(scaling, f"{size}x{size}"))

    violations = sum(r.violations for r in rows)
    print(f"\nRuns: {len(rows)}; committed collision violations: {violations}")
    if violations:
        sys.exit(1)


if __name__ == "__main__":
    main()
