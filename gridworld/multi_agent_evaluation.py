"""Multi-agent evaluation: reproducible scenarios, a runner and precise metrics.

No Pygame dependency. ``python benchmark_multi_agent.py`` runs the suite.

Metric definitions (per scenario run)
-------------------------------------
agents             number of agents
arrived            agents in state ARRIVED at the end of the run
completion_rate    arrived / agents
outcome            COMPLETED     every agent arrived
                   UNREACHABLE   no agent can still move and at least one goal
                                 is unreachable on the static map
                   STUCK         agents still have plans but no move is possible
                                 (fixed point of the deterministic simulation)
                   TICK_LIMIT    max_ticks reached while agents were still moving
ticks              simulation ticks executed
makespan           tick on which the last agent arrived; None unless COMPLETED
total_moves        committed one-cell moves (all agents)
avg_moves          total_moves / agents
total_wait         ticks in which an agent with a plan was refused a move
avg_wait/max_wait  per-agent mean / maximum of waiting ticks
planning_ms        wall-clock time spent in path planning (initial + replans)
planning_rate      plans per second = plans computed / planning time
vertex/edge/occupied/following
                   detected conflicts by type (see simulation.py); vertex counts
                   contested cells, edge counts swapping pairs, occupied and
                   following count rejected proposals
rejected           all rejected movement proposals
violations         committed collision/invariant violations (must be 0)
prolonged_blocks   times an agent reached ``block_threshold`` consecutive waits
circular_ticks     ticks whose wait-for graph contained a cycle
invalidations      plans dropped because the environment changed
median/p95 tick ms simulation compute time per tick (excludes planning and any
                   rendering); p95 uses the nearest-rank method
moves_per_sec      total_moves / total tick compute time

"Detected conflicts" are *potential* collisions that the simulation refused;
a committed collision would show up in ``violations``.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections import deque
from dataclasses import dataclass, field

from gridworld.agent import AgentState
from gridworld.environment import GridEnvironment, Position
from gridworld.scheduling import SchedulingPolicy
from gridworld.simulation import Simulation, SimulationStatus


# --------------------------------------------------------------------------- #
# Scenario description
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AgentSpec:
    start: Position
    goal: Position
    algorithm: str = "A*"


@dataclass(frozen=True)
class ObstacleEvent:
    """Add obstacles just before tick ``before_tick + 1`` (i.e. after that many ticks)."""

    before_tick: int
    cells: tuple[Position, ...]


@dataclass(frozen=True)
class MultiScenario:
    name: str
    rows: int
    cols: int
    obstacles: frozenset[Position]
    agents: tuple[AgentSpec, ...]
    events: tuple[ObstacleEvent, ...] = ()
    purpose: str = ""

    def build(
        self, policy: SchedulingPolicy = SchedulingPolicy.FIXED, block_threshold: int = 10
    ) -> Simulation:
        env = GridEnvironment(self.rows, self.cols)
        for cell in self.obstacles:
            env.add_obstacle(cell)
        sim = Simulation(env, policy=policy, block_threshold=block_threshold)
        for spec in self.agents:
            sim.add_agent(spec.start, spec.goal, spec.algorithm)
        return sim


def _walls_except(rows: int, cols: int, free: set[Position]) -> frozenset[Position]:
    return frozenset((r, c) for r in range(rows) for c in range(cols) if (r, c) not in free)


def _component(env: GridEnvironment, origin: Position) -> list[Position]:
    """Free cells connected to ``origin`` (flood fill), in a deterministic order."""
    seen = {origin}
    queue = deque([origin])
    while queue:
        cell = queue.popleft()
        for nxt in env.neighbors(cell):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return sorted(seen)


# --------------------------------------------------------------------------- #
# Scenarios A-F
# --------------------------------------------------------------------------- #
def scenario_independent(n_agents: int = 8, size: int = 20) -> MultiScenario:
    """A: agents in separate rows of an open grid; nobody's path touches another's."""
    agents = tuple(AgentSpec((2 * i, 0), (2 * i, size - 1)) for i in range(n_agents))
    return MultiScenario(
        f"A independent ({n_agents} agents, {size}x{size})", size, size, frozenset(), agents,
        purpose="basic multi-agent correctness: expect zero conflicts",
    )


def scenario_intersection() -> MultiScenario:
    """B: '+'-shaped corridors; two agents reach the centre on the same tick."""
    n, mid = 11, 5
    free = {(mid, c) for c in range(n)} | {(r, mid) for r in range(n)}
    agents = (AgentSpec((mid, 0), (mid, n - 1)), AgentSpec((0, mid), (n - 1, mid)))
    return MultiScenario(
        "B shared intersection (2 agents)", n, n, _walls_except(n, n, free), agents,
        purpose="vertex conflict resolution",
    )


def scenario_four_way_intersection() -> MultiScenario:
    """B2: four agents cross a '+' intersection, two pairs travelling head-on."""
    n, mid = 11, 5
    free = {(mid, c) for c in range(n)} | {(r, mid) for r in range(n)}
    agents = (
        AgentSpec((mid, 0), (mid, n - 1)), AgentSpec((mid, n - 1), (mid, 1)),
        AgentSpec((0, mid), (n - 1, mid)), AgentSpec((n - 1, mid), (1, mid)),
    )
    return MultiScenario(
        "B2 four-way intersection (4 agents)", n, n, _walls_except(n, n, free), agents,
        purpose="vertex conflict followed by circular blocking",
    )


def scenario_head_on() -> MultiScenario:
    """C: two agents enter a one-cell-wide corridor from opposite ends."""
    length = 15
    free = {(1, c) for c in range(length)}
    agents = (AgentSpec((1, 0), (1, length - 1)), AgentSpec((1, length - 1), (1, 0)))
    return MultiScenario(
        "C head-on corridor (2 agents)", 3, length, _walls_except(3, length, free), agents,
        purpose="edge conflict; unsolvable without cooperative planning",
    )


def scenario_one_way_bottleneck(n_agents: int = 13, size: int = 21) -> MultiScenario:
    """D1: a column of agents squeezes through a single gap, all travelling the
    same way (no opposing traffic): isolates queueing and waiting."""
    wall, gap = size // 2, size // 2
    obstacles = frozenset((r, wall) for r in range(size) if r != gap)
    first = gap - n_agents // 2
    agents = tuple(AgentSpec((r, 0), (r, size - 1)) for r in range(first, first + n_agents))
    return MultiScenario(
        f"D1 one-way bottleneck ({n_agents} agents)", size, size, obstacles, agents,
        purpose="queueing and waiting at a single shared bottleneck",
    )


def scenario_congested(n_agents: int = 16, seed: int = 3) -> MultiScenario:
    """D2: agents cross a wall with two one-cell gaps (shared bottlenecks)."""
    size, wall = 24, 12
    gaps = {(6, wall), (17, wall)}
    obstacles = frozenset((r, wall) for r in range(size) if (r, wall) not in gaps)
    rng = random.Random(seed)
    left = [(r, c) for r in range(size) for c in range(0, 4)]
    right = [(r, c) for r in range(size) for c in range(size - 4, size)]
    starts, goals = rng.sample(left, n_agents), rng.sample(right, n_agents)
    agents = tuple(AgentSpec(s, g) for s, g in zip(starts, goals))
    return MultiScenario(
        f"D2 two-gap congestion ({n_agents} agents, seed {seed})", size, size, obstacles, agents,
        purpose="waiting time and congestion at shared bottlenecks",
    )


def scenario_dynamic_obstacle() -> MultiScenario:
    """E: after 4 ticks a wall appears across every agent's path (gap at the bottom)."""
    size = 15
    agents = tuple(AgentSpec((r, 0), (r, size - 1)) for r in (1, 4, 7, 10))
    wall = tuple((r, 8) for r in range(size - 1))  # row 14 stays open
    return MultiScenario(
        "E dynamic obstacle (4 agents)", size, size, frozenset(), agents,
        events=(ObstacleEvent(4, wall),),
        purpose="plan invalidation, safe stop and replanning",
    )


def scenario_random(n_agents: int, size: int, density: float = 0.1, seed: int = 1) -> MultiScenario:
    """F: random obstacles; distinct starts and goals drawn from one connected region."""
    env = GridEnvironment(size, size)
    env.generate_random_obstacles(density, seed=seed)
    rng = random.Random(seed)
    free = [(r, c) for r in range(size) for c in range(size) if env.is_free((r, c))]
    region = _component(env, max(free, key=lambda p: len(env.neighbors(p))))
    if len(region) < 2 * n_agents:
        raise ValueError("Region too small for that many agents.")
    cells = rng.sample(region, 2 * n_agents)
    agents = tuple(AgentSpec(s, g) for s, g in zip(cells[:n_agents], cells[n_agents:]))
    return MultiScenario(
        f"F random {size}x{size} ({n_agents} agents, seed {seed})", size, size,
        frozenset(env.obstacles()), agents, purpose="scaling with agent count",
    )


def standard_scenarios() -> list[MultiScenario]:
    return [
        scenario_independent(),
        scenario_intersection(),
        scenario_four_way_intersection(),
        scenario_head_on(),
        scenario_one_way_bottleneck(),
        scenario_congested(),
        scenario_dynamic_obstacle(),
    ]


SCALING_COUNTS = (1, 5, 10, 25, 50, 100)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MultiAgentResult:
    scenario: str
    policy: str
    agents: int
    arrived: int
    outcome: str
    ticks: int
    makespan: int | None
    total_moves: int
    total_wait: int
    max_wait: int
    vertex: int
    edge: int
    occupied: int
    following: int
    rejected: int
    violations: int
    prolonged_blocks: int
    circular_ticks: int
    invalidations: int
    plans: int
    planning_ms: float
    median_tick_ms: float
    p95_tick_ms: float
    moves_per_sec: float
    trace: tuple = field(default=(), compare=False, repr=False)

    @property
    def completion_rate(self) -> float:
        return self.arrived / self.agents if self.agents else 0.0

    @property
    def avg_moves(self) -> float:
        return self.total_moves / self.agents if self.agents else 0.0

    @property
    def avg_wait(self) -> float:
        return self.total_wait / self.agents if self.agents else 0.0

    @property
    def planning_rate(self) -> float:
        return self.plans / (self.planning_ms / 1000) if self.planning_ms > 0 else math.inf

    def outcome_key(self) -> tuple:
        """Everything that must be identical across repeated runs (no timings)."""
        return (self.arrived, self.outcome, self.ticks, self.makespan, self.total_moves,
                self.total_wait, self.max_wait, self.vertex, self.edge, self.occupied,
                self.following, self.rejected, self.violations, self.prolonged_blocks,
                self.circular_ticks, self.invalidations, self.plans, self.trace)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in (0, 100])."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def run_scenario(
    scenario: MultiScenario,
    policy: SchedulingPolicy = SchedulingPolicy.FIXED,
    max_ticks: int = 2000,
    block_threshold: int = 10,
) -> MultiAgentResult:
    """Plan every agent, then tick until COMPLETED / STUCK / max_ticks.

    Obstacle events are applied through ``Simulation.add_obstacle``; agents
    whose plans are invalidated replan from their current position on the
    next tick. A STUCK state ends the run early only when no event is pending
    (otherwise the event could still change the outcome).
    """
    sim = scenario.build(policy, block_threshold)
    t0 = time.perf_counter()
    plans = len(sim.plan())
    planning_s = time.perf_counter() - t0
    pending = sorted(scenario.events, key=lambda e: e.before_tick)
    trace = []
    makespan = None

    while sim.tick_count < max_ticks:
        while pending and pending[0].before_tick == sim.tick_count:
            for cell in pending.pop(0).cells:
                sim.add_obstacle(cell)
        result = sim.tick()
        trace.append(tuple((m.agent_id, m.target) for m in result.moves))
        if result.invalidated:
            t0 = time.perf_counter()
            plans += len(sim.plan(list(result.invalidated)))
            planning_s += time.perf_counter() - t0
        if all(a.state is AgentState.ARRIVED for a in sim.agents):
            makespan = sim.tick_count
            break
        if sim.status is SimulationStatus.COMPLETED:
            break
        if sim.status is SimulationStatus.STUCK and not pending:
            break

    agents = sim.agents
    arrived = sum(a.state is AgentState.ARRIVED for a in agents)
    if arrived == len(agents):
        outcome = "COMPLETED"
    elif sim.status is SimulationStatus.COMPLETED:
        outcome = "UNREACHABLE"
    elif sim.status is SimulationStatus.STUCK:
        outcome = "STUCK"
    else:
        outcome = "TICK_LIMIT"

    s = sim.stats
    durations = s.tick_durations_ms
    tick_seconds = sum(durations) / 1000
    waits = [a.waiting_ticks for a in agents]
    return MultiAgentResult(
        scenario=scenario.name,
        policy=policy.value,
        agents=len(agents),
        arrived=arrived,
        outcome=outcome,
        ticks=sim.tick_count,
        makespan=makespan,
        total_moves=s.moves,
        total_wait=sum(waits),
        max_wait=max(waits, default=0),
        vertex=s.vertex_conflicts,
        edge=s.edge_conflicts,
        occupied=s.occupied_conflicts,
        following=s.following_conflicts,
        rejected=s.rejected_proposals,
        violations=s.collision_violations,
        prolonged_blocks=s.prolonged_block_events,
        circular_ticks=s.circular_wait_ticks,
        invalidations=s.invalidations,
        plans=plans,
        planning_ms=planning_s * 1000,
        median_tick_ms=statistics.median(durations) if durations else 0.0,
        p95_tick_ms=percentile(durations, 95),
        moves_per_sec=s.moves / tick_seconds if tick_seconds > 0 else 0.0,
        trace=tuple(trace),
    )


def run_repeated(
    scenario: MultiScenario, policy: SchedulingPolicy, repeats: int = 5, **kwargs
) -> MultiAgentResult:
    """Run ``repeats`` times; outcomes must be identical, timings are medians."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    runs = [run_scenario(scenario, policy, **kwargs) for _ in range(repeats)]
    if any(r.outcome_key() != runs[0].outcome_key() for r in runs):
        raise RuntimeError(f"{scenario.name} is not deterministic under {policy.value}.")
    first = runs[0]
    return MultiAgentResult(**{
        **{k: getattr(first, k) for k in first.__dataclass_fields__},
        "planning_ms": statistics.median(r.planning_ms for r in runs),
        "median_tick_ms": statistics.median(r.median_tick_ms for r in runs),
        "p95_tick_ms": statistics.median(r.p95_tick_ms for r in runs),
        "moves_per_sec": statistics.median(r.moves_per_sec for r in runs),
    })


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def format_results(rows: list[MultiAgentResult]) -> str:
    lines = [
        "| Scenario | Policy | Outcome | Arrived | Ticks | Makespan | Moves | Wait (tot/avg/max) "
        "| Vertex | Edge | Occupied | Following | Rejected | Violations | Prolonged | Circular ticks "
        "| Invalidations | Median tick (ms) | p95 tick (ms) |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.scenario} | {r.policy} | {r.outcome} | {r.arrived}/{r.agents} | {r.ticks} | "
            f"{'—' if r.makespan is None else r.makespan} | {r.total_moves} | "
            f"{r.total_wait}/{r.avg_wait:.1f}/{r.max_wait} | {r.vertex} | {r.edge} | {r.occupied} | "
            f"{r.following} | {r.rejected} | {r.violations} | {r.prolonged_blocks} | "
            f"{r.circular_ticks} | {r.invalidations} | {r.median_tick_ms:.4f} | {r.p95_tick_ms:.4f} |"
        )
    return "\n".join(lines)


def format_scaling(rows: list[MultiAgentResult], label: str) -> str:
    """Aggregate scaling runs per agent count (all seeds included, none dropped)."""
    groups: dict[int, list[MultiAgentResult]] = {}
    for r in rows:
        groups.setdefault(r.agents, []).append(r)
    lines = [
        f"| Agents ({label}) | Runs | Completed runs | Arrived | Completion | Stuck runs | "
        "Mean ticks | Total wait | Rejected | Violations | Planning (ms, mean) | Plans/s | "
        "Median tick (ms) | p95 tick (ms) | Moves/s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, rs in sorted(groups.items()):
        arrived, total = sum(r.arrived for r in rs), sum(r.agents for r in rs)
        planning = statistics.mean(r.planning_ms for r in rs)
        lines.append(
            f"| {n} | {len(rs)} | {sum(r.outcome == 'COMPLETED' for r in rs)} | {arrived}/{total} | "
            f"{arrived / total:.0%} | {sum(r.outcome == 'STUCK' for r in rs)} | "
            f"{statistics.mean(r.ticks for r in rs):.1f} | {sum(r.total_wait for r in rs)} | "
            f"{sum(r.rejected for r in rs)} | {sum(r.violations for r in rs)} | {planning:.2f} | "
            f"{statistics.mean(r.planning_rate for r in rs):,.0f} | "
            f"{statistics.median(r.median_tick_ms for r in rs):.4f} | "
            f"{statistics.median(r.p95_tick_ms for r in rs):.4f} | "
            f"{statistics.median(r.moves_per_sec for r in rs):,.0f} |"
        )
    return "\n".join(lines)
