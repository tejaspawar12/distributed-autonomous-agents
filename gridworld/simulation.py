"""Deterministic, discrete-time multi-agent simulation (no Pygame dependency).

The ``Simulation`` owns a set of ``Agent`` objects sharing one
``GridEnvironment``. Time advances in ticks; in every tick each agent moves at
most one cell. Agents plan independently with the V2 algorithms (they ignore
each other when planning); the simulation keeps them from colliding while
they execute.

Tick sequence (``Simulation.tick``)
-----------------------------------
1. Capture: snapshot every agent's position and build the occupancy map.
   Fail loudly if the committed state is invalid (e.g. the environment was
   edited behind the simulation's back).
2. Eligibility: agents with a plan. A plan made against an older environment
   version is invalidated here and its agent does not move.
3. Proposals: ask each eligible agent for ``next_move()``. Read-only: nothing
   moves while proposals are collected.
4. Static validation: the target must be in bounds, free and orthogonally
   adjacent (defensive; a valid plan always satisfies this).
5. Conflict classification against the tick-start occupancy (see below).
6. Resolution: among agents proposing the same free cell, the highest-priority
   agent (``scheduling.priority_order``) wins.
7. Pre-commit check: the resulting positions must be distinct, otherwise a bug
   is reported *before* anything is changed.
8. Commit: accepted agents ``step()`` along their paths.
9. Bookkeeping: rejected agents ``record_wait``; statistics, prolonged-blocking
   detection and the wait-for graph are updated; invariants are re-checked.

Collision model (conservative)
------------------------------
* VERTEX: two or more agents propose the same free cell -> one enters.
* EDGE: two agents propose swapping cells -> both rejected.
* OCCUPIED: the target holds an agent that is not moving -> rejected.
* FOLLOWING: the target holds an agent that is trying to move away this tick
  -> rejected anyway. Allowing it would be safe only if the leader's move is
  guaranteed to succeed, which requires resolving chains of dependencies.
  Rejecting it keeps the rule simple and order-independent, at the cost of
  throughput: a queue of agents advances with a one-cell gap, roughly half
  the speed of a perfectly packed queue.
Idle, arrived and unreachable agents occupy their cells like any other agent.

Consequences that are provable for this model (static environment, no
outside intervention):
* Only vertex conflicts depend on priority; every other rejection depends on
  occupancy alone.
* If a tick commits no move (and invalidates no plan), the next tick will see
  exactly the same proposals and rejections: the simulation is at a fixed
  point (status STUCK) until something outside it changes.
* Every move advances an agent along its finite path, so the simulation
  reaches COMPLETED or STUCK within (sum of remaining path lengths + 1) ticks.
"""

from __future__ import annotations

import time
from collections.abc import Collection
from dataclasses import dataclass, field
from enum import Enum

from gridworld.agent import Agent, AgentState
from gridworld.environment import GridEnvironment, GridError, Position
from gridworld.pathfinding import SearchResult, manhattan
from gridworld.scheduling import SchedulingPolicy, priority_order


class SimulationError(GridError):
    """Invalid simulation operation, or a broken safety invariant."""


class ConflictKind(Enum):
    VERTEX = "vertex"
    EDGE = "edge"
    OCCUPIED = "occupied"
    FOLLOWING = "following"
    STATIC = "static"  # proposal violates the environment; should never happen


class SimulationStatus(Enum):
    RUNNING = "Running"  # some agent still has a plan and the last tick made progress
    STUCK = "Stuck"  # agents have plans but the last tick moved nobody: fixed point
    COMPLETED = "Completed"  # no agent has a plan left (arrived, unreachable or idle)


@dataclass(frozen=True)
class Move:
    agent_id: str
    source: Position
    target: Position


@dataclass(frozen=True)
class Rejection:
    agent_id: str
    source: Position
    target: Position
    kind: ConflictKind
    blocker: str | None  # agent it is waiting for (None for STATIC)


@dataclass(frozen=True)
class TickResult:
    tick: int  # number of this tick (1 = first tick)
    moves: tuple[Move, ...]
    rejections: tuple[Rejection, ...]
    invalidated: tuple[str, ...]  # agents whose plans were dropped (environment changed)
    circular_waits: tuple[tuple[str, ...], ...]  # cycles in the wait-for graph
    status: SimulationStatus
    duration_ms: float
    silent: tuple[str, ...] = ()  # agents with a plan that did not propose (V4: no reply)


@dataclass
class SimulationStats:
    """Cumulative counters since the last reset. See README for definitions."""

    ticks: int = 0
    moves: int = 0
    vertex_conflicts: int = 0  # contested cells (one per cell, however many contenders)
    edge_conflicts: int = 0  # swapping pairs (one per pair)
    occupied_conflicts: int = 0  # proposals into a cell held by a stationary agent
    following_conflicts: int = 0  # proposals into a cell being vacated this tick
    static_rejections: int = 0  # proposals violating the environment (expected 0)
    rejected_proposals: int = 0  # all rejected proposals, every kind
    collision_violations: int = 0  # invariant violations found after commit (must be 0)
    invalidations: int = 0  # plans dropped because the environment changed
    prolonged_block_events: int = 0  # times an agent reached block_threshold waits
    circular_wait_ticks: int = 0  # ticks in which the wait-for graph had a cycle
    missed_proposals: int = 0  # V4: agents with a plan that sent no proposal in time
    tick_durations_ms: list[float] = field(default_factory=list)


class TaskOutcome(Enum):
    """What the agents achieved, as opposed to ``SimulationStatus`` (lifecycle).

    ``SimulationStatus.COMPLETED`` only means "no agent holds a plan any
    more"; it says nothing about success. Use ``summarize_outcome`` before
    telling a user the run "completed".
    """

    IN_PROGRESS = "In progress"  # lifecycle RUNNING
    AWAITING_PLAN = "Waiting for plans"  # some agents need (re)planning; not terminal
    STUCK = "Stuck"  # lifecycle STUCK: agents hold plans but none can move
    ALL_ARRIVED = "All agents arrived"
    INCOMPLETE = "Finished incomplete"  # nothing left to run, but some agents did not arrive


@dataclass(frozen=True)
class OutcomeSummary:
    outcome: TaskOutcome
    total: int
    arrived: tuple[str, ...]
    unreachable: tuple[str, ...]  # no path on the static map
    unavailable: tuple[str, ...]  # e.g. disconnected agent processes (supplied by caller)
    awaiting_plan: tuple[str, ...]  # has a goal, no plan, not arrived, still reachable/available
    no_goal: tuple[str, ...]

    @property
    def success(self) -> bool:
        return self.outcome is TaskOutcome.ALL_ARRIVED

    def not_arrived_detail(self) -> str:
        parts = []
        for label, ids in (("unreachable", self.unreachable), ("disconnected", self.unavailable),
                           ("waiting for a plan", self.awaiting_plan), ("no goal", self.no_goal)):
            if ids:
                parts.append(f"{len(ids)} {label} ({', '.join(ids)})")
        return "; ".join(parts)

    def label(self) -> str:
        counts = f"{len(self.arrived)}/{self.total} arrived"
        if self.outcome is TaskOutcome.INCOMPLETE:
            return f"Finished incomplete: {counts}"
        if self.outcome is TaskOutcome.ALL_ARRIVED:
            return f"All arrived ({counts})"
        return f"{self.outcome.value} ({counts})"


def summarize_outcome(sim: "Simulation", unavailable: Collection[str] = ()) -> OutcomeSummary:
    """Classify every agent and derive the task outcome. Pure: reads only.

    ``unavailable``: agents the caller knows cannot act (e.g. their process
    disconnected). Agents that disconnect before reaching their goals are not
    counted as arrived (the simulation still holds their last authoritative
    position). Agents that already reached their goals retain their
    successful arrival status.
    """
    unavailable_set = set(unavailable)
    arrived, unreachable, gone, awaiting, no_goal = [], [], [], [], []
    for agent in sim.agents:
        aid = agent.agent_id
        if agent.state is AgentState.ARRIVED:
            arrived.append(aid)
        elif aid in unavailable_set:
            gone.append(aid)
        elif agent.state is AgentState.UNREACHABLE:
            unreachable.append(aid)
        elif agent.goal is None:
            no_goal.append(aid)
        elif not agent.has_plan:
            awaiting.append(aid)
    if sim.status is SimulationStatus.RUNNING:
        outcome = TaskOutcome.IN_PROGRESS
    elif sim.status is SimulationStatus.STUCK:
        outcome = TaskOutcome.STUCK
    elif awaiting:
        outcome = TaskOutcome.AWAITING_PLAN
    elif sim.agents and len(arrived) == len(sim.agents):
        outcome = TaskOutcome.ALL_ARRIVED
    else:
        outcome = TaskOutcome.INCOMPLETE
    return OutcomeSummary(outcome, len(sim.agents), tuple(arrived), tuple(unreachable),
                          tuple(gone), tuple(awaiting), tuple(no_goal))


def find_violations(
    env: GridEnvironment,
    agents: list[Agent] | tuple[Agent, ...],
    previous: dict[str, Position] | None = None,
) -> list[str]:
    """Safety invariants of a committed state. Empty list = valid.

    * every agent is inside the grid and not on an obstacle
    * no two agents share a cell
    * (with ``previous``) every agent moved at most one orthogonal step
    """
    problems = []
    seen: dict[Position, str] = {}
    for agent in agents:
        pos = agent.position
        if not env.in_bounds(pos):
            problems.append(f"{agent.agent_id} is outside the grid at {pos}")
            continue
        if env.is_obstacle(pos):
            problems.append(f"{agent.agent_id} is on an obstacle at {pos}")
        if pos in seen:
            problems.append(f"{agent.agent_id} and {seen[pos]} share cell {pos}")
        seen[pos] = agent.agent_id
        if previous is not None and agent.agent_id in previous:
            if manhattan(previous[agent.agent_id], pos) > 1:
                problems.append(
                    f"{agent.agent_id} jumped {previous[agent.agent_id]} -> {pos}"
                )
    return problems


def _wait_for_cycles(edges: dict[str, str]) -> list[tuple[str, ...]]:
    """Cycles in a graph where each node has at most one outgoing edge.

    ``edges[a] = b`` means "a is waiting for b". Each node is visited once:
    O(n) time. Returned cycles are rotated to start at their smallest id so
    the output is deterministic.
    """
    state: dict[str, int] = {}  # 1 = on current walk, 2 = finished
    cycles = []
    for start in edges:
        if start in state:
            continue
        walk = []
        node: str | None = start
        while node is not None and node not in state:
            state[node] = 1
            walk.append(node)
            node = edges.get(node)
        if node is not None and state.get(node) == 1:  # closed a loop on this walk
            cycle = walk[walk.index(node):]
            i = cycle.index(min(cycle))
            cycles.append(tuple(cycle[i:] + cycle[:i]))
        for n in walk:
            state[n] = 2
    return cycles


class Simulation:
    """Central, single-threaded orchestrator for several agents in one environment."""

    def __init__(
        self,
        env: GridEnvironment,
        policy: SchedulingPolicy = SchedulingPolicy.FIXED,
        block_threshold: int = 10,
        strict: bool = True,
    ) -> None:
        if block_threshold < 1:
            raise SimulationError("block_threshold must be >= 1")
        self._env = env
        self.policy = policy
        # Consecutive waits after which an agent counts as "prolonged blocking".
        self.block_threshold = block_threshold
        # strict: raise SimulationError on any invariant violation (recommended).
        self.strict = strict
        self._agents: dict[str, Agent] = {}  # insertion order = registration order
        self._next_id = 1
        self.tick_count = 0
        self.stats = SimulationStats()
        self.status = SimulationStatus.COMPLETED
        self.last_tick: TickResult | None = None

    # ------------------------------------------------------------------ #
    # Read-only views
    # ------------------------------------------------------------------ #
    @property
    def env(self) -> GridEnvironment:
        return self._env

    @property
    def agents(self) -> tuple[Agent, ...]:
        return tuple(self._agents.values())

    @property
    def agent_ids(self) -> tuple[str, ...]:
        return tuple(self._agents)

    def get(self, agent_id: str) -> Agent:
        try:
            return self._agents[agent_id]
        except KeyError:
            raise SimulationError(f"No agent {agent_id!r}.") from None

    def occupancy(self) -> dict[Position, str]:
        """Cell -> id of the agent standing on it."""
        return {a.position: a.agent_id for a in self._agents.values()}

    def agent_at(self, pos: Position) -> Agent | None:
        for agent in self._agents.values():
            if agent.position == pos:
                return agent
        return None

    def reserved_cells(self) -> set[Position]:
        """Cells obstacles may not cover: agent positions, starts and goals."""
        cells: set[Position] = set()
        for a in self._agents.values():
            cells.update((a.position, a.start))
            if a.goal is not None:
                cells.add(a.goal)
        return cells

    def counts(self) -> dict[str, int]:
        """How many agents are in each condition (for UI and reports)."""
        agents = self._agents.values()
        return {
            "total": len(self._agents),
            "active": sum(a.has_plan for a in agents),
            "waiting": sum(a.is_waiting for a in agents),
            "moving": sum(a.has_plan and not a.is_waiting for a in agents),
            "prolonged": sum(
                a.has_plan and a.consecutive_waits >= self.block_threshold for a in agents
            ),
            "arrived": sum(a.state is AgentState.ARRIVED for a in agents),
            "unreachable": sum(a.state is AgentState.UNREACHABLE for a in agents),
            "idle": sum(a.state is AgentState.IDLE for a in agents),
        }

    # ------------------------------------------------------------------ #
    # Agent lifecycle
    # ------------------------------------------------------------------ #
    def add_agent(
        self,
        start: Position,
        goal: Position | None = None,
        algorithm: str = "A*",
        agent_id: str | None = None,
    ) -> Agent:
        """Create and register an agent. Ids default to A1, A2, ... (never reused)."""
        if agent_id is None:
            agent_id = f"A{self._next_id}"
            while agent_id in self._agents:  # skip ids taken explicitly
                self._next_id += 1
                agent_id = f"A{self._next_id}"
            self._next_id += 1
        elif agent_id in self._agents:
            raise SimulationError(f"Agent id {agent_id!r} already exists.")
        for other in self._agents.values():
            if start == other.position:
                raise SimulationError(f"Cell {start} is occupied by {other.agent_id}.")
            if start == other.start:
                raise SimulationError(f"Cell {start} is the start of {other.agent_id}.")
        if goal is not None:
            self._require_unique_goal(goal, exclude=None)
        agent = Agent(agent_id, self._env, start, goal, algorithm)  # validates cells
        self._agents[agent_id] = agent
        return agent

    def remove_agent(self, agent_id: str) -> None:
        self.get(agent_id)
        del self._agents[agent_id]

    def set_goal(self, agent_id: str, goal: Position) -> None:
        agent = self.get(agent_id)
        self._require_unique_goal(goal, exclude=agent_id)
        agent.set_goal(goal)

    def set_algorithm(self, agent_id: str, algorithm: str) -> None:
        agent = self.get(agent_id)
        Agent._require_algorithm(algorithm)
        agent.algorithm = algorithm

    def plan(self, agent_ids: list[str] | None = None) -> dict[str, SearchResult]:
        """Plan independently for the given agents (default: all with a goal).

        Each agent plans from its current position on the static environment,
        ignoring other agents. Agents without a goal are skipped.
        """
        ids = list(self._agents) if agent_ids is None else agent_ids
        results = {}
        for agent_id in ids:
            agent = self.get(agent_id)
            if agent.goal is not None:
                results[agent_id] = agent.plan()
        if any(a.has_plan for a in self._agents.values()):
            self.status = SimulationStatus.RUNNING
        return results

    def reset_agent(self, agent_id: str) -> None:
        """Send one agent back to its start (rejected if another agent stands there)."""
        agent = self.get(agent_id)
        holder = self.agent_at(agent.start)
        if holder is not None and holder is not agent:
            raise SimulationError(
                f"Cannot reset {agent_id}: its start {agent.start} is occupied by {holder.agent_id}."
            )
        agent.reset()

    def reset(self) -> None:
        """Every agent back to its start (starts are distinct); clear ticks and statistics."""
        for agent in self._agents.values():
            agent.reset()
        self.tick_count = 0
        self.stats = SimulationStats()
        self.status = SimulationStatus.COMPLETED
        self.last_tick = None

    def clear(self) -> None:
        """Remove every agent and reset counters."""
        self._agents.clear()
        self._next_id = 1
        self.reset()

    # ------------------------------------------------------------------ #
    # Environment edits that preserve the simulation's invariants
    # ------------------------------------------------------------------ #
    def add_obstacle(self, pos: Position) -> None:
        if pos in self.reserved_cells():
            raise SimulationError(f"Cell {pos} is an agent's position, start or goal.")
        self._env.add_obstacle(pos)

    def remove_obstacle(self, pos: Position) -> None:
        self._env.remove_obstacle(pos)

    def clear_obstacles(self) -> None:
        self._env.clear_obstacles()

    def generate_random_obstacles(self, density: float, seed: int | None = None) -> int:
        return self._env.generate_random_obstacles(density, seed, reserved=self.reserved_cells())

    def resize(self, rows: int, cols: int) -> None:
        """Resize, unless that would cut off an agent's position, start or goal.

        Rejecting is deliberate: agents are never silently deleted or moved.
        """
        outside = sorted(
            a.agent_id for a in self._agents.values()
            if any(
                p is not None and not (0 <= p[0] < rows and 0 <= p[1] < cols)
                for p in (a.position, a.start, a.goal)
            )
        )
        if outside:
            raise SimulationError(
                f"Resize to {rows}x{cols} would cut off agents {', '.join(outside)}."
            )
        self._env.resize(rows, cols)

    # ------------------------------------------------------------------ #
    # Simulation tick
    # ------------------------------------------------------------------ #
    def tick(self, participants: Collection[str] | None = None) -> TickResult:
        """Advance the whole simulation by one discrete time step.

        ``participants`` (V4): if given, only these agents propose a move this
        tick; every other agent with a valid plan stays put, as if it had
        not answered (recorded as a wait with reason "no proposal"). Which
        agents are in the set is decided by the caller (e.g. which network
        replies arrived before the deadline); the order of the set does not
        matter, because resolution always follows registration order and the
        scheduling policy. ``None`` keeps the V3 behaviour (everyone proposes).
        """
        t0 = time.perf_counter()
        env = self._env
        agents = self._agents

        # 1. Capture the committed state.
        previous = {aid: a.position for aid, a in agents.items()}
        problems = find_violations(env, self.agents)
        if problems:
            raise SimulationError("Invalid state before tick: " + "; ".join(problems))
        occupancy = {pos: aid for aid, pos in previous.items()}

        # 2. Eligibility; drop plans made for an older environment.
        invalidated = []
        for aid, agent in agents.items():
            if agent.has_plan and not agent.is_plan_valid():
                agent.invalidate_plan()
                agent.last_blocked_reason = "plan invalidated: environment changed"
                invalidated.append(aid)

        # 3. Proposals (read-only).
        proposals: dict[str, Position] = {}
        silent: list[str] = []
        for aid, agent in agents.items():
            target = agent.next_move()
            if target is None:
                continue
            if participants is not None and aid not in participants:
                silent.append(aid)  # stays put; still occupies its cell
            else:
                proposals[aid] = target

        rejections: list[Rejection] = []
        rejected: set[str] = set()

        def reject(aid: str, kind: ConflictKind, blocker: str | None) -> None:
            rejections.append(Rejection(aid, previous[aid], proposals[aid], kind, blocker))
            rejected.add(aid)

        # 4. Static validation (defence in depth).
        for aid, target in proposals.items():
            if (
                not env.in_bounds(target)
                or env.is_obstacle(target)
                or manhattan(previous[aid], target) != 1
            ):
                reject(aid, ConflictKind.STATIC, None)

        # 5. Occupancy-based conflicts (independent of priority).
        swap_pairs: set[frozenset[str]] = set()
        for aid, target in proposals.items():
            if aid in rejected:
                continue
            occupant = occupancy.get(target)
            if occupant is None:
                continue
            if proposals.get(occupant) == previous[aid]:
                reject(aid, ConflictKind.EDGE, occupant)
                swap_pairs.add(frozenset((aid, occupant)))
            elif occupant in proposals:
                reject(aid, ConflictKind.FOLLOWING, occupant)
            else:
                reject(aid, ConflictKind.OCCUPIED, occupant)

        # 6. Vertex conflicts: contenders for the same free cell; priority decides.
        order = priority_order(list(agents), self.tick_count, self.policy)
        rank = {aid: i for i, aid in enumerate(order)}
        contenders: dict[Position, list[str]] = {}
        for aid in order:  # priority order, so contenders[cell][0] is the winner
            if aid in proposals and aid not in rejected:
                contenders.setdefault(proposals[aid], []).append(aid)
        vertex_cells = 0
        accepted: list[str] = []
        for cell, ids in contenders.items():
            accepted.append(ids[0])
            if len(ids) > 1:
                vertex_cells += 1
                for loser in ids[1:]:
                    reject(loser, ConflictKind.VERTEX, ids[0])
        accepted.sort(key=rank.__getitem__)

        # 7. Pre-commit check: the planned next state must be collision-free.
        planned = dict(previous)
        for aid in accepted:
            planned[aid] = proposals[aid]
        if len(set(planned.values())) != len(planned):
            raise SimulationError(f"Conflict resolution produced overlapping positions: {planned}")

        # 8. Commit.
        moves = []
        for aid in accepted:
            if not agents[aid].step():
                raise SimulationError(f"{aid} failed to commit an accepted move.")
            moves.append(Move(aid, previous[aid], agents[aid].position))

        # 9. Bookkeeping.
        stats = self.stats
        wait_for: dict[str, str] = {}
        for r in rejections:
            agent = agents[r.agent_id]
            agent.record_wait(self._reason(r))
            if agent.consecutive_waits == self.block_threshold:
                stats.prolonged_block_events += 1
            if r.blocker is not None:
                wait_for[r.agent_id] = r.blocker
        cycles = _wait_for_cycles(wait_for)
        for aid in silent:
            agents[aid].record_wait("no proposal received this tick")
            if agents[aid].consecutive_waits == self.block_threshold:
                stats.prolonged_block_events += 1

        violations = find_violations(env, self.agents, previous)
        stats.collision_violations += len(violations)
        if violations and self.strict:
            raise SimulationError("Invariant violated after commit: " + "; ".join(violations))

        kinds = [r.kind for r in rejections]
        stats.ticks += 1
        stats.moves += len(moves)
        stats.vertex_conflicts += vertex_cells
        stats.edge_conflicts += len(swap_pairs)
        stats.occupied_conflicts += kinds.count(ConflictKind.OCCUPIED)
        stats.following_conflicts += kinds.count(ConflictKind.FOLLOWING)
        stats.static_rejections += kinds.count(ConflictKind.STATIC)
        stats.rejected_proposals += len(rejections)
        stats.invalidations += len(invalidated)
        stats.circular_wait_ticks += bool(cycles)
        stats.missed_proposals += len(silent)

        if not any(a.has_plan for a in agents.values()):
            status = SimulationStatus.COMPLETED
        elif not moves and not invalidated and not silent:
            # Fixed point only if everyone who could move actually proposed:
            # a missing network reply is not proof that nobody can move.
            status = SimulationStatus.STUCK
        else:
            status = SimulationStatus.RUNNING
        self.status = status
        self.tick_count += 1

        duration_ms = (time.perf_counter() - t0) * 1000
        stats.tick_durations_ms.append(duration_ms)
        result = TickResult(
            tick=self.tick_count,
            moves=tuple(moves),
            rejections=tuple(rejections),
            invalidated=tuple(invalidated),
            circular_waits=tuple(cycles),
            status=status,
            duration_ms=duration_ms,
            silent=tuple(silent),
        )
        self.last_tick = result
        return result

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _require_unique_goal(self, goal: Position, exclude: str | None) -> None:
        for other in self._agents.values():
            if other.agent_id != exclude and other.goal == goal:
                raise SimulationError(f"Goal {goal} is already the goal of {other.agent_id}.")

    @staticmethod
    def _reason(r: Rejection) -> str:
        if r.kind is ConflictKind.VERTEX:
            return f"vertex conflict at {r.target}: {r.blocker} has priority"
        if r.kind is ConflictKind.EDGE:
            return f"edge conflict: would swap cells with {r.blocker}"
        if r.kind is ConflictKind.OCCUPIED:
            return f"{r.target} occupied by stationary {r.blocker}"
        if r.kind is ConflictKind.FOLLOWING:
            return f"{r.target} still held by {r.blocker} (no following)"
        return f"invalid move to {r.target}"
