"""Entry point: launch the interactive grid-world editor.

Usage:
    python main.py                 # 20 x 20 grid
    python main.py --rows 15 --cols 30
"""

from __future__ import annotations

import argparse

from gridworld.environment import GridEnvironment, GridError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive 2D grid-world environment.")
    parser.add_argument("--rows", type=int, default=20, help="number of rows (default 20)")
    parser.add_argument("--cols", type=int, default=20, help="number of columns (default 20)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        env = GridEnvironment(args.rows, args.cols)
    except GridError as exc:
        raise SystemExit(f"Invalid dimensions: {exc}")

    # Imported here so the environment can be used without Pygame installed.
    from gridworld.app import GridWorldApp

    GridWorldApp(env).run()


if __name__ == "__main__":
    main()
