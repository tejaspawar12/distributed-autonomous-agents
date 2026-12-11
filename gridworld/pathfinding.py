"""Grid pathfinding: BFS, Dijkstra and A*, implemented from scratch.

Graph model
-----------
The grid is an *implicit* graph: nodes are free cells, and edges join a cell to
its free orthogonal neighbours (``GridEnvironment.neighbors``). No adjacency
list is ever materialised.

Cost model
----------
Moving into a cell costs ``CostMap.cost(cell)`` (1.0 everywhere by default).
Costs must be non-negative; ``CostMap`` enforces this on construction.

Conventions shared by all algorithms
------------------------------------
* Coordinates are ``(row, col)``.
* Neighbours are expanded in ``Direction`` order (up, down, left, right), so
  results are deterministic.
* A node counts as "explored" when it is removed from the frontier and
  expanded. That definition is the same for all three algorithms, so
  ``nodes_explored`` is directly comparable.
* The goal test happens when a node is *expanded* (not when it is discovered).
  BFS could stop slightly earlier, but this keeps the comparison fair and is
  required for Dijkstra/A* correctness.
* ``start == goal`` returns a found, zero-length path.
* Start or goal on an obstacle returns a not-found result; a position outside
  the grid raises ``InvalidPositionError``.
* The environment is only read, never modified.
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from gridworld.environment import GridEnvironment, InvalidPositionError, Position


# --------------------------------------------------------------------------- #
# Cost model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CostMap:
    """Cost of *entering* each cell: ``weights.get(cell, default)``."""

    weights: Mapping[Position, float] = field(default_factory=dict)
    default: float = 1.0

    def __post_init__(self) -> None:
        if self.default < 0 or any(w < 0 for w in self.weights.values()):
            raise ValueError("Movement costs must be non-negative.")

    def cost(self, cell: Position) -> float:
        return self.weights.get(cell, self.default)

    @property
    def min_cost(self) -> float:
        """Smallest possible step cost; scales the A* heuristic to stay admissible."""
        return min([self.default, *self.weights.values()])


UNIFORM_COST = CostMap()


# --------------------------------------------------------------------------- #
# Result type
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SearchResult:
    """Outcome of one search. Identical shape for every algorithm."""

    algorithm: str
    start: Position
    goal: Position
    path: tuple[Position, ...]  # start..goal inclusive; empty if no path exists
    path_cost: float  # math.inf if no path exists
    explored: tuple[Position, ...]  # nodes in the order they were expanded
    time_ms: float  # wall-clock planning time of the search itself

    @property
    def found(self) -> bool:
        return bool(self.path)

    @property
    def path_length(self) -> int | None:
        """Number of moves (edges) on the path, or None if no path exists."""
        return len(self.path) - 1 if self.path else None

    @property
    def nodes_explored(self) -> int:
        return len(self.explored)


SearchFn = Callable[[GridEnvironment, Position, Position, CostMap], SearchResult]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def manhattan(a: Position, b: Position) -> int:
    """|dr| + |dc|: the exact move count between two cells on an empty 4-connected grid."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def reconstruct_path(
    came_from: Mapping[Position, Position | None], goal: Position
) -> list[Position]:
    """Follow parent pointers back from ``goal`` to the start (whose parent is None)."""
    path = [goal]
    parent = came_from[goal]
    while parent is not None:
        path.append(parent)
        parent = came_from[parent]
    path.reverse()
    return path


def path_cost(path: list[Position] | tuple[Position, ...], costs: CostMap) -> float:
    """Total cost of a path (entering every cell after the first)."""
    if not path:
        return math.inf
    return float(sum(costs.cost(cell) for cell in path[1:]))


def is_valid_path(
    env: GridEnvironment, path: list[Position] | tuple[Position, ...],
    start: Position, goal: Position,
) -> bool:
    """True if ``path`` runs start -> goal over free cells using single orthogonal moves."""
    if not path or path[0] != start or path[-1] != goal:
        return False
    if any(not env.in_bounds(p) or env.is_obstacle(p) for p in path):
        return False
    return all(manhattan(a, b) == 1 for a, b in zip(path, path[1:]))


def _blocked_endpoints(env: GridEnvironment, start: Position, goal: Position) -> bool:
    """Validate endpoints. Raises if outside the grid; True if either is an obstacle."""
    for name, pos in (("start", start), ("goal", goal)):
        if not env.in_bounds(pos):
            raise InvalidPositionError(f"{name} {pos!r} is outside the grid.")
    return env.is_obstacle(start) or env.is_obstacle(goal)


def _result(
    name: str, start: Position, goal: Position, path: list[Position],
    explored: list[Position], elapsed_s: float, costs: CostMap,
) -> SearchResult:
    return SearchResult(
        algorithm=name,
        start=start,
        goal=goal,
        path=tuple(path),
        path_cost=path_cost(path, costs),
        explored=tuple(explored),
        time_ms=elapsed_s * 1000,
    )


# --------------------------------------------------------------------------- #
# Breadth-first search
# --------------------------------------------------------------------------- #
def bfs(
    env: GridEnvironment, start: Position, goal: Position,
    costs: CostMap = UNIFORM_COST,
) -> SearchResult:
    """Breadth-first search with a FIFO queue.

    Explores in rings of equal move count, so the first time the goal is
    expanded the path has the fewest moves. BFS ignores ``costs`` while
    searching (it is only used to report the cost of the path it found);
    therefore it is optimal for *cost* only when every step costs the same.

    Time O(V + E), space O(V); on a grid E <= 4V, so both are O(rows * cols).
    """
    if _blocked_endpoints(env, start, goal):
        return _result("BFS", start, goal, [], [], 0.0, costs)

    t0 = time.perf_counter()
    frontier: deque[Position] = deque([start])
    # Parent pointers. Its keys double as the visited set: a cell is marked
    # when first discovered, so it is enqueued at most once.
    came_from: dict[Position, Position | None] = {start: None}
    explored: list[Position] = []
    found = False

    while frontier:
        current = frontier.popleft()
        explored.append(current)
        if current == goal:
            found = True
            break
        for nxt in env.neighbors(current):
            if nxt not in came_from:
                came_from[nxt] = current
                frontier.append(nxt)

    path = reconstruct_path(came_from, goal) if found else []
    elapsed = time.perf_counter() - t0
    return _result("BFS", start, goal, path, explored, elapsed, costs)


# --------------------------------------------------------------------------- #
# Dijkstra / A* (shared best-first core)
# --------------------------------------------------------------------------- #
def _best_first(
    name: str, env: GridEnvironment, start: Position, goal: Position,
    costs: CostMap, heuristic: Callable[[Position], float],
) -> SearchResult:
    """Best-first search ordered by f = g + h, using a binary heap.

    With h = 0 this is Dijkstra. With a consistent h it is A*. In both cases a
    node's g is final the first time it is popped, so a closed set is safe.

    Heap entries are (f, h, tie, node):
      * h as a secondary key prefers nodes nearer the goal among equal f
        (fewer expansions for A*; a no-op for Dijkstra, where h = 0)
      * ``tie`` is an insertion counter: deterministic FIFO among equal keys,
        and it stops the heap from ever comparing positions.
    Outdated entries are skipped when popped ("lazy deletion") instead of
    using a decrease-key operation, which heapq does not provide.
    """
    if _blocked_endpoints(env, start, goal):
        return _result(name, start, goal, [], [], 0.0, costs)

    t0 = time.perf_counter()
    counter = itertools.count()
    g: dict[Position, float] = {start: 0.0}  # best known cost from start
    came_from: dict[Position, Position | None] = {start: None}
    closed: set[Position] = set()
    h0 = heuristic(start)
    heap: list[tuple[float, float, int, Position]] = [(h0, h0, next(counter), start)]
    explored: list[Position] = []
    found = False

    while heap:
        _, _, _, current = heapq.heappop(heap)
        if current in closed:
            continue  # stale entry: a cheaper route was already expanded
        closed.add(current)
        explored.append(current)
        if current == goal:
            found = True
            break
        g_current = g[current]
        for nxt in env.neighbors(current):
            if nxt in closed:
                continue
            new_g = g_current + costs.cost(nxt)
            if new_g < g.get(nxt, math.inf):
                g[nxt] = new_g
                came_from[nxt] = current
                h = heuristic(nxt)
                heapq.heappush(heap, (new_g + h, h, next(counter), nxt))

    path = reconstruct_path(came_from, goal) if found else []
    elapsed = time.perf_counter() - t0
    return _result(name, start, goal, path, explored, elapsed, costs)


def dijkstra(
    env: GridEnvironment, start: Position, goal: Position,
    costs: CostMap = UNIFORM_COST,
) -> SearchResult:
    """Dijkstra's algorithm: expand nodes in order of cumulative cost g.

    Optimal for any non-negative step costs.
    Time O((V + E) log V) with a binary heap, space O(V).
    """
    return _best_first("Dijkstra", env, start, goal, costs, heuristic=lambda _: 0.0)


def astar(
    env: GridEnvironment, start: Position, goal: Position,
    costs: CostMap = UNIFORM_COST,
) -> SearchResult:
    """A* search with a Manhattan-distance heuristic.

    h(n) = manhattan(n, goal) * costs.min_cost. Every move changes the
    Manhattan distance by exactly 1 and costs at least ``min_cost``, so h never
    overestimates (admissible) and h(a) <= cost(a, b) + h(b) (consistent).
    That keeps A* optimal while usually exploring far fewer nodes.

    Worst case matches Dijkstra: time O((V + E) log V), space O(V).
    """
    scale = costs.min_cost
    return _best_first(
        "A*", env, start, goal, costs, heuristic=lambda n: manhattan(n, goal) * scale
    )


# Registry used by the agent, UI and benchmarks. Insertion order = display order.
ALGORITHMS: dict[str, SearchFn] = {"BFS": bfs, "Dijkstra": dijkstra, "A*": astar}
