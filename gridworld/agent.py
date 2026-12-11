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
    ) -> None:
        self._env = env
        self._require_free(start, "start")
        self.agent_id = agent_id
        self._start = start
        self._position = start
        self._goal: Position | None = None
        self._path: list[Position] = []
        self._path_index = 0  # index in _path of the current position
        self._state = AgentState.IDLE
        self._planned_version: int | None = None
        self.last_result: SearchResult | None = None
        self.steps_taken = 0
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

    # ------------------------------------------------------------------ #
    # Goal and planning
    # ------------------------------------------------------------------ #
    def set_goal(self, goal: Position) -> None:
        self._require_free(goal, "goal")
        self._goal = goal
        self._clear_plan(AgentState.IDLE)

    def plan(self, algorithm: str = "A*", costs: CostMap = UNIFORM_COST) -> SearchResult:
        """Plan a route from the current position to the goal.

        Ends in READY (path found), ARRIVED (already at the goal) or
        UNREACHABLE (no path). The environment is not modified.
        """
        if self._goal is None:
            raise AgentError("Agent has no destination.")
        if algorithm not in ALGORITHMS:
            raise AgentError(f"Unknown algorithm {algorithm!r}; choose from {list(ALGORITHMS)}.")

        self._clear_plan(AgentState.PLANNING)
        result = ALGORITHMS[algorithm](self._env, self._position, self._goal, costs)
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
        return result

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

    def _require_free(self, pos: Position, name: str) -> None:
        if not self._env.in_bounds(pos):
            raise AgentError(f"Agent {name} {pos!r} is outside the environment.")
        if self._env.is_obstacle(pos):
            raise AgentError(f"Agent {name} {pos} is an obstacle.")
