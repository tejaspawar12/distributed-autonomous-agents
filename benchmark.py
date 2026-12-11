"""Run the pathfinding benchmark suite and print a Markdown table.

Usage:
    python benchmark.py               # 15 timed repeats per algorithm/scenario
    python benchmark.py --repeats 31

Needs no Pygame. Times are median planning time only (no rendering).
"""

from __future__ import annotations

import argparse
import platform
import sys

from gridworld.evaluation import consistency_problems, format_table, run_benchmarks


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BFS, Dijkstra and A*.")
    parser.add_argument("--repeats", type=int, default=15, help="timed runs per measurement")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    rows = run_benchmarks(repeats=args.repeats)
    print(f"Python {platform.python_version()} on {platform.platform()}; "
          f"median of {args.repeats} runs after 1 warm-up.\n")
    print(format_table(rows))

    problems = consistency_problems(rows)
    print()
    if problems:
        print("CONSISTENCY PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print("Consistency check passed: all algorithms agree on reachability; "
          "Dijkstra and A* agree on optimal cost; BFS matches on uniform-cost scenarios.")


if __name__ == "__main__":
    main()
