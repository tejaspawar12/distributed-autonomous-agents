"""Entry point: launch the interactive grid world.

Usage:
    python main.py                       # single-agent mode (V2), 20 x 20 grid
    python main.py --multi               # multi-agent mode (V3)
    python main.py --rows 15 --cols 30

Press M inside the app to switch between modes; the environment is kept.
"""

from __future__ import annotations

import argparse

from gridworld.environment import GridEnvironment, GridError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive 2D grid-world environment.")
    parser.add_argument("--rows", type=int, default=20, help="number of rows (default 20)")
    parser.add_argument("--cols", type=int, default=20, help="number of columns (default 20)")
    parser.add_argument("--multi", action="store_true", help="start in multi-agent mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        env = GridEnvironment(args.rows, args.cols)
    except GridError as exc:
        raise SystemExit(f"Invalid dimensions: {exc}")

    # Imported here so the environment can be used without Pygame installed.
    import pygame

    from gridworld.app import WINDOW_SIZE, GridWorldApp
    from gridworld.multi_app import MultiAgentApp

    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    mode: str | None = "multi" if args.multi else "single"
    try:
        while mode is not None:
            app = MultiAgentApp(env) if mode == "multi" else GridWorldApp(env)
            mode = app.run_loop(screen)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
