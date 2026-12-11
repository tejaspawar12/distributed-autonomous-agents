"""Core grid-world environment logic.

This module has NO dependency on Pygame (or any UI). Agents, training loops,
tests and future services should interact with the world only through the
public methods of ``GridEnvironment``.

Coordinates are ``(row, col)`` tuples, zero-indexed, with ``(0, 0)`` at the
top-left corner.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum, IntEnum

Position = tuple[int, int]


class Direction(Enum):
    """The four grid moves, as (d_row, d_col). Order is fixed so searches are deterministic."""

    UP = (-1, 0)
    DOWN = (1, 0)
    LEFT = (0, -1)
    RIGHT = (0, 1)

    def apply(self, pos: Position) -> Position:
        return (pos[0] + self.value[0], pos[1] + self.value[1])


class Cell(IntEnum):
    """Contents of a single grid cell. Int values allow a compact matrix export."""

    FREE = 0
    OBSTACLE = 1


class GridError(ValueError):
    """Base class for all environment errors."""


class InvalidPositionError(GridError):
    """Raised when a coordinate is malformed or outside the grid."""


class InvalidOperationError(GridError):
    """Raised when an operation would leave the environment in an invalid state."""


@dataclass(frozen=True)
class EnvironmentStats:
    """Read-only snapshot of environment statistics."""

    rows: int
    cols: int
    total_cells: int
    obstacle_count: int
    free_count: int
    obstacle_density: float  # fraction in [0, 1]
    start: Position | None
    goal: Position | None


class GridEnvironment:
    """A rectangular 2D grid of free cells and obstacles, with optional start and goal.

    Invariants enforced by every public method:
      * start and goal, when set, are inside the grid
      * start and goal never overlap each other
      * start and goal never sit on an obstacle
    """

    MIN_SIZE = 2
    MAX_SIZE = 100

    def __init__(self, rows: int = 20, cols: int = 20) -> None:
        self._validate_dimensions(rows, cols)
        self._rows = rows
        self._cols = cols
        self._grid: list[list[Cell]] = self._empty_grid(rows, cols)
        self._start: Position | None = None
        self._goal: Position | None = None
        # Incremented on every state change. Consumers (e.g. an agent holding a
        # planned path) compare versions to detect that their view is stale.
        self._version = 0

    # ------------------------------------------------------------------ #
    # Read-only properties
    # ------------------------------------------------------------------ #
    @property
    def version(self) -> int:
        """Monotonic change counter; differs whenever cells, start, goal or size change."""
        return self._version

    @property
    def rows(self) -> int:
        return self._rows

    @property
    def cols(self) -> int:
        return self._cols

    @property
    def start(self) -> Position | None:
        return self._start

    @property
    def goal(self) -> Position | None:
        return self._goal

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def in_bounds(self, pos: Position) -> bool:
        """True if ``pos`` is a well-formed coordinate inside the grid."""
        if not self._is_well_formed(pos):
            return False
        row, col = pos
        return 0 <= row < self._rows and 0 <= col < self._cols

    def get_cell(self, pos: Position) -> Cell:
        self._require_in_bounds(pos)
        row, col = pos
        return self._grid[row][col]

    def is_obstacle(self, pos: Position) -> bool:
        return self.get_cell(pos) is Cell.OBSTACLE

    def is_free(self, pos: Position) -> bool:
        return self.get_cell(pos) is Cell.FREE

    def obstacles(self) -> set[Position]:
        """All obstacle coordinates."""
        return {
            (r, c)
            for r in range(self._rows)
            for c in range(self._cols)
            if self._grid[r][c] is Cell.OBSTACLE
        }

    def neighbors(self, pos: Position) -> list[Position]:
        """Free, in-bounds 4-connected neighbours of ``pos``, in ``Direction`` order.

        This is the adjacency function of the implicit graph that the grid
        represents: nodes are free cells, edges join orthogonal neighbours.
        """
        result = []
        for direction in Direction:
            row, col = direction.apply(pos)
            if 0 <= row < self._rows and 0 <= col < self._cols:
                if self._grid[row][col] is Cell.FREE:
                    result.append((row, col))
        return result

    def to_matrix(self) -> list[list[int]]:
        """Copy of the grid as a list of int rows (0 = free, 1 = obstacle)."""
        return [[int(cell) for cell in row] for row in self._grid]

    def stats(self) -> EnvironmentStats:
        total = self._rows * self._cols
        obstacle_count = sum(row.count(Cell.OBSTACLE) for row in self._grid)
        return EnvironmentStats(
            rows=self._rows,
            cols=self._cols,
            total_cells=total,
            obstacle_count=obstacle_count,
            free_count=total - obstacle_count,
            obstacle_density=obstacle_count / total,
            start=self._start,
            goal=self._goal,
        )

    # ------------------------------------------------------------------ #
    # Obstacles
    # ------------------------------------------------------------------ #
    def add_obstacle(self, pos: Position) -> None:
        self._require_in_bounds(pos)
        if pos == self._start:
            raise InvalidOperationError(f"Cannot place obstacle on start {pos}.")
        if pos == self._goal:
            raise InvalidOperationError(f"Cannot place obstacle on goal {pos}.")
        row, col = pos
        if self._grid[row][col] is not Cell.OBSTACLE:
            self._grid[row][col] = Cell.OBSTACLE
            self._version += 1

    def remove_obstacle(self, pos: Position) -> None:
        self._require_in_bounds(pos)
        row, col = pos
        if self._grid[row][col] is not Cell.FREE:
            self._grid[row][col] = Cell.FREE
            self._version += 1

    def toggle_obstacle(self, pos: Position) -> bool:
        """Flip a cell between free and obstacle. Returns True if it is now an obstacle."""
        if self.is_obstacle(pos):
            self.remove_obstacle(pos)
            return False
        self.add_obstacle(pos)
        return True

    def clear_obstacles(self) -> None:
        self._grid = self._empty_grid(self._rows, self._cols)
        self._version += 1

    def generate_random_obstacles(
        self, density: float = 0.25, seed: int | None = None,
        reserved: Iterable[Position] = (),
    ) -> int:
        """Replace all obstacles with a random layout.

        ``density`` is the fraction of *eligible* cells (cells that are not the
        start, goal or in ``reserved``) that become obstacles. ``reserved`` lets
        callers protect extra cells, e.g. agent positions. Pass ``seed`` for
        reproducible layouts. Returns the number of obstacles placed.
        """
        if not 0.0 <= density <= 1.0:
            raise InvalidOperationError(f"Density must be in [0, 1], got {density}.")
        rng = random.Random(seed)
        reserved = set(reserved) | {p for p in (self._start, self._goal) if p is not None}
        eligible = [
            (r, c)
            for r in range(self._rows)
            for c in range(self._cols)
            if (r, c) not in reserved
        ]
        count = round(len(eligible) * density)
        self.clear_obstacles()
        for row, col in rng.sample(eligible, count):
            self._grid[row][col] = Cell.OBSTACLE
        return count

    # ------------------------------------------------------------------ #
    # Start / goal
    # ------------------------------------------------------------------ #
    def set_start(self, pos: Position) -> None:
        self._validate_endpoint(pos, other=self._goal, name="start", other_name="goal")
        self._start = pos
        self._version += 1

    def set_goal(self, pos: Position) -> None:
        self._validate_endpoint(pos, other=self._start, name="goal", other_name="start")
        self._goal = pos
        self._version += 1

    def clear_start(self) -> None:
        self._start = None
        self._version += 1

    def clear_goal(self) -> None:
        self._goal = None
        self._version += 1

    # ------------------------------------------------------------------ #
    # Whole-environment operations
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Clear all obstacles, start and goal. Dimensions are kept."""
        self.clear_obstacles()
        self._start = None
        self._goal = None

    def resize(self, rows: int, cols: int) -> None:
        """Change dimensions, keeping whatever content still fits.

        Start/goal that fall outside the new bounds are cleared.
        """
        self._validate_dimensions(rows, cols)
        new_grid = self._empty_grid(rows, cols)
        for r in range(min(rows, self._rows)):
            for c in range(min(cols, self._cols)):
                new_grid[r][c] = self._grid[r][c]
        self._rows, self._cols, self._grid = rows, cols, new_grid
        if self._start is not None and not self.in_bounds(self._start):
            self._start = None
        if self._goal is not None and not self.in_bounds(self._goal):
            self._goal = None
        self._version += 1

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _empty_grid(rows: int, cols: int) -> list[list[Cell]]:
        return [[Cell.FREE] * cols for _ in range(rows)]

    @classmethod
    def _validate_dimensions(cls, rows: int, cols: int) -> None:
        for name, value in (("rows", rows), ("cols", cols)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise InvalidOperationError(f"{name} must be an int, got {value!r}.")
            if not cls.MIN_SIZE <= value <= cls.MAX_SIZE:
                raise InvalidOperationError(
                    f"{name} must be between {cls.MIN_SIZE} and {cls.MAX_SIZE}, got {value}."
                )

    @staticmethod
    def _is_well_formed(pos: object) -> bool:
        # bool is a subclass of int; reject it explicitly so (True, 0) is invalid.
        return (
            isinstance(pos, tuple)
            and len(pos) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in pos)
        )

    def _require_in_bounds(self, pos: Position) -> None:
        if not self._is_well_formed(pos):
            raise InvalidPositionError(f"Position must be a (row, col) int tuple, got {pos!r}.")
        if not self.in_bounds(pos):
            raise InvalidPositionError(
                f"Position {pos} is outside the {self._rows}x{self._cols} grid."
            )

    def _validate_endpoint(
        self, pos: Position, other: Position | None, name: str, other_name: str
    ) -> None:
        self._require_in_bounds(pos)
        if pos == other:
            raise InvalidOperationError(f"{name} cannot overlap the {other_name} at {pos}.")
        if self.is_obstacle(pos):
            raise InvalidOperationError(f"{name} cannot be placed on an obstacle at {pos}.")
