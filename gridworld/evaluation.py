"""Algorithm evaluation: reproducible scenarios, repeated timing, comparison tables.

No Pygame dependency. Run ``python benchmark.py`` for the standard suite.

Methodology
-----------
* Every algorithm runs on the *same* environment instance with the same start,
  goal and cost map.
* Each search is run once untimed (warm-up), then ``repeats`` times; the
  reported time is the **median** of those runs, which resists outliers from
  OS scheduling and garbage collection.
* Time is planning time only, as measured inside the search function
  (``SearchResult.time_ms``). Environment construction, result formatting and
  any rendering or animation are excluded.
* Path, cost and explored count are deterministic, so they come from one run;
  the runs are checked to agree.
* Random layouts come from fixed seeds. Scenarios that are meant to be
  solvable use the first seed (counting up from the base seed) whose layout
  has a path, so the suite is identical on every machine.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from gridworld.environment import GridEnvironment, Position
from gridworld.pathfinding import ALGORITHMS, UNIFORM_COST, CostMap, SearchResult, bfs


# --------------------------------------------------------------------------- #
# Scenarios
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Scenario:
    """A fully specified, reproducible planning problem."""

    name: str
    rows: int
    cols: int
    obstacles: frozenset[Position]
    start: Position
    goal: Position
    costs: CostMap = UNIFORM_COST

    def build(self) -> GridEnvironment:
        env = GridEnvironment(self.rows, self.cols)
        for cell in self.obstacles:
            env.add_obstacle(cell)
        env.set_start(self.start)
        env.set_goal(self.goal)
        return env


def empty_scenario(n: int) -> Scenario:
    return Scenario(f"empty {n}x{n}", n, n, frozenset(), (0, 0), (n - 1, n - 1))


def random_scenario(
    n: int, density: float, seed: int, label: str, require_path: bool = True
) -> Scenario:
    """Random obstacles from a fixed seed. Corners are start and goal.

    With ``require_path`` the first solvable seed in seed, seed+1, ... is used.
    """
    start, goal = (0, 0), (n - 1, n - 1)
    for attempt in range(seed, seed + 1000):
        env = GridEnvironment(n, n)
        env.set_start(start)
        env.set_goal(goal)
        env.generate_random_obstacles(density, seed=attempt)
        if not require_path or bfs(env, start, goal).found:
            return Scenario(
                f"{label} {n}x{n} ({density:.0%}, seed {attempt})",
                n, n, frozenset(env.obstacles()), start, goal,
            )
    raise RuntimeError(f"No solvable layout found for {label} {n}x{n}.")


def narrow_passages_scenario(n: int) -> Scenario:
    """Vertical walls every 4 columns, each with a one-cell gap alternating
    bottom/top: a serpentine corridor that forces long detours."""
    obstacles: set[Position] = set()
    for k, col in enumerate(range(2, n - 1, 4)):
        gap_row = n - 1 if k % 2 == 0 else 0
        obstacles.update((row, col) for row in range(n) if row != gap_row)
    return Scenario(f"narrow passages {n}x{n}", n, n, frozenset(obstacles), (0, 0), (n - 1, n - 1))


def unreachable_scenario(n: int, seed: int = 7) -> Scenario:
    """Sparse random obstacles plus a goal in the centre walled in on all four
    sides: every algorithm must exhaust the reachable region to prove failure.

    The base layout is a solvable corner-to-corner one, so the start is
    connected to a large region rather than being trivially boxed in."""
    base = random_scenario(n, 0.15, seed, "tmp", require_path=True)
    goal = (n // 2, n // 2)
    ring = {(goal[0] + dr, goal[1] + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))}
    obstacles = (set(base.obstacles) | ring) - {goal, base.start}
    return Scenario(f"unreachable {n}x{n}", n, n, frozenset(obstacles), base.start, goal)


def weighted_terrain_scenario(n: int = 20, mud_cost: float = 5.0) -> Scenario:
    """No obstacles; a band of expensive 'mud' between start and goal, except
    along the top and bottom rows. Fewest moves = straight through the mud;
    lowest cost = a longer detour around it."""
    row = n // 2
    band = range(n // 4, n - n // 4)
    weights = {(r, c): mud_cost for r in range(1, n - 1) for c in band}
    return Scenario(
        f"weighted terrain {n}x{n} (mud x{mud_cost:g})",
        n, n, frozenset(), (row, 0), (row, n - 1), CostMap(weights),
    )


def default_scenarios() -> list[Scenario]:
    """The standard benchmark suite."""
    return [
        empty_scenario(20),
        empty_scenario(50),
        empty_scenario(100),
        random_scenario(20, 0.15, seed=1, label="sparse"),
        random_scenario(50, 0.15, seed=1, label="sparse"),
        random_scenario(100, 0.15, seed=1, label="sparse"),
        random_scenario(50, 0.35, seed=1, label="dense"),
        random_scenario(100, 0.35, seed=1, label="dense"),
        narrow_passages_scenario(50),
        unreachable_scenario(50),
        weighted_terrain_scenario(20),
    ]


# --------------------------------------------------------------------------- #
# Running and reporting
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BenchmarkRow:
    scenario: str
    algorithm: str
    found: bool
    path_length: int | None
    path_cost: float
    nodes_explored: int
    median_ms: float
    repeats: int
    uniform_cost: bool  # every step costs the same, so BFS is cost-optimal too


def compare_algorithms(
    env: GridEnvironment, start: Position, goal: Position,
    costs: CostMap = UNIFORM_COST, repeats: int = 5,
) -> list[tuple[SearchResult, float]]:
    """Run every algorithm on the same problem. Returns (result, median_ms) per algorithm."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    out = []
    for search in ALGORITHMS.values():
        search(env, start, goal, costs)  # warm-up, not timed
        runs = [search(env, start, goal, costs) for _ in range(repeats)]
        if any(r.path != runs[0].path for r in runs):
            raise RuntimeError(f"{runs[0].algorithm} is not deterministic.")
        out.append((runs[0], statistics.median(r.time_ms for r in runs)))
    return out


def run_scenario(scenario: Scenario, repeats: int = 15) -> list[BenchmarkRow]:
    env = scenario.build()
    return [
        BenchmarkRow(
            scenario=scenario.name,
            algorithm=result.algorithm,
            found=result.found,
            path_length=result.path_length,
            path_cost=result.path_cost,
            nodes_explored=result.nodes_explored,
            median_ms=median_ms,
            repeats=repeats,
            uniform_cost=not scenario.costs.weights,
        )
        for result, median_ms in compare_algorithms(
            env, scenario.start, scenario.goal, scenario.costs, repeats
        )
    ]


def run_benchmarks(
    scenarios: list[Scenario] | None = None, repeats: int = 15
) -> list[BenchmarkRow]:
    rows: list[BenchmarkRow] = []
    for scenario in scenarios or default_scenarios():
        rows.extend(run_scenario(scenario, repeats))
    return rows


def consistency_problems(rows: list[BenchmarkRow]) -> list[str]:
    """Cross-check algorithms per scenario. Returns human-readable problems (empty = OK).

    * all algorithms must agree on whether a path exists
    * Dijkstra and A* must find the same (optimal) cost
    * on uniform-cost scenarios BFS must match that cost too
    """
    problems = []
    by_scenario: dict[str, dict[str, BenchmarkRow]] = {}
    for row in rows:
        by_scenario.setdefault(row.scenario, {})[row.algorithm] = row
    for name, algos in by_scenario.items():
        if len({r.found for r in algos.values()}) > 1:
            problems.append(f"{name}: algorithms disagree on reachability")
            continue
        d, a, b = algos["Dijkstra"], algos["A*"], algos["BFS"]
        if not math.isclose(d.path_cost, a.path_cost):
            problems.append(f"{name}: Dijkstra cost {d.path_cost} != A* cost {a.path_cost}")
        if b.uniform_cost:
            if not math.isclose(b.path_cost, d.path_cost):
                problems.append(f"{name}: BFS cost {b.path_cost} != Dijkstra {d.path_cost}")
    return problems


def format_table(rows: list[BenchmarkRow]) -> str:
    """Markdown table of benchmark rows."""
    lines = [
        "| Scenario | Algorithm | Found | Path length | Path cost | Nodes explored | Median time (ms) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        length = "—" if r.path_length is None else str(r.path_length)
        cost = "—" if math.isinf(r.path_cost) else f"{r.path_cost:g}"
        lines.append(
            f"| {r.scenario} | {r.algorithm} | {'yes' if r.found else 'no'} | "
            f"{length} | {cost} | {r.nodes_explored} | {r.median_ms:.3f} |"
        )
    return "\n".join(lines)
