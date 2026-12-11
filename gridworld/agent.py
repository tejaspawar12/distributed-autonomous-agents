"""A single autonomous navigation agent (no Pygame dependency).

The agent is a discrete-step entity: something external (the UI's timer, a
test, a future simulation loop driving many agents) calls ``step()`` to move
it. Whether navigation is "running" or "paused" is therefore the caller's
concern, not the agent's; the agent only records what it is capable of doing.

State machine
-------------
::

    IDLE ──plan()──> PLANNING ──path found──> READY ──step()──> MOVING ──reaches goal──> ARRIVED
                        │                       │                  │
                        └──no path──> UNREACHABLE                  │
                                                                   │
    READY / MOVING ──environment changed or invalidate_plan()──> IDLE
    any state ──reset()──> IDLE (back at the start position)

PLANNING is transient while planning is synchronous; it exists so the state
machine stays the same if planning later becomes asynchronous.

Multi-agent support (V3)
------------------------
``next_move()`` reports the cell the agent *would* enter without moving it, so a
simulation can collect every agent's proposal before committing any of them.
Waiting is not a separate state: an agent that has a plan but was not allowed
to move keeps its plan (READY/MOVING) and its wait counters go up
(``record_wait``). ``is_waiting`` exposes that condition.
"""

from __future__ import annotations

from enum import Enum

from gridworld.environment import Direction, GridEnvironment, GridError, Position
from gridworld.pathfinding import ALGORITHMS, UNIFORM_COST, CostMap, SearchResult


class AgentState(Enum):
    IDLE = "Idle"
    PLANNING = "Planning"
    READY = "Ready"
    MOVING = "Moving"
    ARRIVED = "Arrived"
    UNREACHABLE = "Unreachable"


class AgentError(GridError):
    """Raised for invalid agent operations (bad moves, missing goal, ...)."""


class Agent:
    """One agent with an identity, a position, a destination and a plan."""

    def __init__(
        self,
        agent_id: str,
        env: GridEnvironment,
        start: Position,
        goal: Position | None = None,
        algorithm: str = "A*",
    ) -> None:
        self._env = env
        self._require_free(start, "start")
        self._require_algorithm(algorithm)
        self.agent_id = agent_id
        self.algorithm = algorithm  # used by plan() when no algorithm is given
        self._start = start
        self._position = start
        self._goal: Position | None = None
        self._path: list[Position] = []
        self._path_index = 0  # index in _path of the current position
        self._state = AgentState.IDLE
        self._planned_version: int | None = None
        self.last_result: SearchResult | None = None
        self.steps_taken = 0
        # Waiting statistics, updated by whoever schedules the agent (V3 simulation).
        self.waiting_ticks = 0  # total ticks spent unable to move while having a plan
        self.consecutive_waits = 0  # current run of waits; reset by a successful move
        self.last_blocked_reason: str | None = None
        if goal is not None:
            self.set_goal(goal)

    # ------------------------------------------------------------------ #
    # Read-only views
    # ------------------------------------------------------------------ #
    @property
    def position(self) -> Position:
        return self._position

    @property
    def start(self) -> Position:
        return self._start

    @property
    def goal(self) -> Position | None:
        return self._goal

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def path(self) -> tuple[Position, ...]:
        return tuple(self._path)

    @property
    def remaining_path(self) -> tuple[Position, ...]:
        """Cells still to visit, excluding the current position."""
        return tuple(self._path[self._path_index + 1:])

    @property
    def has_plan(self) -> bool:
        return self._state in (AgentState.READY, AgentState.MOVING)

    def is_plan_valid(self) -> bool:
        """True if a plan exists and the environment has not changed since it was made."""
        return self.has_plan and self._planned_version == self._env.version

    @property
    def is_waiting(self) -> bool:
        """Has a plan but was blocked on its most recent scheduling attempt."""
        return self.has_plan and self.consecutive_waits > 0

    def next_move(self) -> Position | None:
        """The cell ``step()`` would enter, or None if there is no valid plan.

        Read-only: never moves the agent or changes its state, so it is safe to
        call for every agent before any of them moves.
        """
        if not self.is_plan_valid():
            return None
        return self._path[self._path_index + 1]

    def record_wait(self, reason: str) -> None:
        """Note that the agent was scheduled but not allowed to move this tick."""
        self.waiting_ticks += 1
        self.consecutive_waits += 1
        self.last_blocked_reason = reason

    # ------------------------------------------------------------------ #
    # Goal and planning
    # ------------------------------------------------------------------ #
    def set_goal(self, goal: Position) -> None:
        self._require_free(goal, "goal")
        self._goal = goal
        self._clear_plan(AgentState.IDLE)

    def plan(
        self, algorithm: str | None = None, costs: CostMap = UNIFORM_COST
    ) -> SearchResult:
        """Plan a route from the current position to the goal.

        Uses ``algorithm`` if given, otherwise ``self.algorithm`` (default "A*").
        Ends in READY (path found), ARRIVED (already at the goal) or
        UNREACHABLE (no path). The environment is not modified.
        """
        if self._goal is None:
            raise AgentError("Agent has no destination.")
        algorithm = self.algorithm if algorithm is None else algorithm
        self._require_algorithm(algorithm)

        self._clear_plan(AgentState.PLANNING)
        result = ALGORITHMS[algorithm](self._env, self._position, self._goal, costs)
        self._apply_result(result)
        return result

    def adopt_plan(self, result: SearchResult, env_version: int) -> bool:
        """Accept a plan computed elsewhere (e.g. by a worker thread or process).

        Rejected (returns False, agent unchanged) if it is stale: computed for
        another environment version, start position or goal. This is how
        results from parallel planners are validated before use.
        """
        if (
            env_version != self._env.version
            or result.start != self._position
            or result.goal != self._goal
        ):
            return False
        self._clear_plan(AgentState.PLANNING)
        self._apply_result(result)
        return True

    def _apply_result(self, result: SearchResult) -> None:
        self.last_result = result
        if not result.found:
            self._state = AgentState.UNREACHABLE
        elif result.path_length == 0:
            self._state = AgentState.ARRIVED
        else:
            self._path = list(result.path)
            self._path_index = 0
            self._planned_version = self._env.version
            self._state = AgentState.READY

    def invalidate_plan(self) -> None:
        """Drop the current plan (the agent stays where it is)."""
        self._clear_plan(AgentState.IDLE)

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #
    def step(self) -> bool:
        """Advance one cell along the plan.

        Returns True if the agent moved. If the environment changed since
        planning, the plan is invalidated and False is returned: the agent
        never follows a route that may cross a newly added obstacle.
        """
        if not self.has_plan:
            return False
        if not self.is_plan_valid():
            self.invalidate_plan()
            return False

        nxt = self._path[self._path_index + 1]
        self._move_to(nxt)
        self.consecutive_waits = 0
        self._path_index += 1
        self._state = AgentState.MOVING
        if self._position == self._goal:
            self._state = AgentState.ARRIVED
            self._path_index = len(self._path) - 1
        return True

    def move(self, direction: Direction) -> None:
        """Manual single move (e.g. for testing or a future learned policy).

        A manual move abandons any current plan.
        """
        self._move_to(direction.apply(self._position))
        self._clear_plan(AgentState.IDLE)
        if self._position == self._goal:
            self._state = AgentState.ARRIVED

    def reset(self) -> None:
        """Return to the start position and forget the plan."""
        self._position = self._start
        self.steps_taken = 0
        self.waiting_ticks = 0
        self.consecutive_waits = 0
        self.last_blocked_reason = None
        self.last_result = None
        self._clear_plan(AgentState.IDLE)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _move_to(self, target: Position) -> None:
        """The only place position changes. Enforces every movement rule."""
        dr, dc = target[0] - self._position[0], target[1] - self._position[1]
        if abs(dr) + abs(dc) != 1:
            raise AgentError(f"Illegal move {self._position} -> {target}: not a 4-neighbour.")
        if not self._env.in_bounds(target):
            raise AgentError(f"Illegal move to {target}: outside the environment.")
        if self._env.is_obstacle(target):
            raise AgentError(f"Illegal move to {target}: cell is an obstacle.")
        self._position = target
        self.steps_taken += 1

    def _clear_plan(self, new_state: AgentState) -> None:
        self._path = []
        self._path_index = 0
        self._planned_version = None
        self._state = new_state

    @staticmethod
    def _require_algorithm(algorithm: str) -> None:
        if algorithm not in ALGORITHMS:
            raise AgentError(f"Unknown algorithm {algorithm!r}; choose from {list(ALGORITHMS)}.")

    def _require_free(self, pos: Position, name: str) -> None:
        if not self._env.in_bounds(pos):
            raise AgentError(f"Agent {name} {pos!r} is outside the environment.")
        if self._env.is_obstacle(pos):
            raise AgentError(f"Agent {name} {pos} is an obstacle.")
