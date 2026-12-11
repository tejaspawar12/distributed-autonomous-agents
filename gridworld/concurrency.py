"""Experimental: plan many agents' paths sequentially, with threads, or with processes.

This module is deliberately SEPARATE from the simulation. The simulation stays
single-threaded and deterministic; this is a measurement harness that answers
"would parallel planning help, on this interpreter, for this workload?"
(See ``benchmark_concurrency.py`` and the README for measured answers.)

Safety rules followed by every strategy
---------------------------------------
* Workers never see the live ``GridEnvironment``. They get an immutable
  ``EnvSnapshot`` (frozen dataclass of plain values) and build their own
  private grid from it, so a worker cannot modify shared state at all.
  Thread workers share one grid built from the snapshot; the pathfinding
  functions only read it (verified by tests).
* Workers return ``PlanOutcome`` values tagged with the agent id and the
  environment version they were computed for. Only the main thread applies
  them, through ``Agent.adopt_plan``, which rejects stale results.
* Process workers receive the snapshot once, in the pool initializer, rather
  than with every task; results leave out the explored-node list (thousands
  of tuples) because the caller only needs the path and summary numbers.
* Worker functions are module-level so they can be pickled for macOS's
  ``spawn`` start method; scripts using process pools need a
  ``if __name__ == "__main__":`` guard.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
from collections.abc import Iterable
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass

from gridworld.environment import GridEnvironment, Position
from gridworld.pathfinding import ALGORITHMS, SearchResult


@dataclass(frozen=True)
class EnvSnapshot:
    """Immutable, picklable copy of the static environment at one version."""

    rows: int
    cols: int
    obstacles: frozenset[Position]
    version: int

    @classmethod
    def from_env(cls, env: GridEnvironment) -> EnvSnapshot:
        return cls(env.rows, env.cols, frozenset(env.obstacles()), env.version)

    def build(self) -> GridEnvironment:
        """A fresh, private grid with the snapshot's cells (its own version counter)."""
        env = GridEnvironment(self.rows, self.cols)
        for cell in self.obstacles:
            env.add_obstacle(cell)
        return env


@dataclass(frozen=True)
class PlanTask:
    agent_id: str
    start: Position
    goal: Position
    algorithm: str = "A*"


@dataclass(frozen=True)
class PlanOutcome:
    agent_id: str
    result: SearchResult  # explored list omitted unless requested (see nodes_explored)
    nodes_explored: int
    env_version: int  # snapshot version the plan was computed against
    worker: str  # "pid:thread" that computed it (shows how work was distributed)


def plan_one(
    env: GridEnvironment, task: PlanTask, env_version: int, keep_explored: bool = False
) -> PlanOutcome:
    """Pure planning step shared by every strategy."""
    result = ALGORITHMS[task.algorithm](env, task.start, task.goal)
    nodes = result.nodes_explored
    if not keep_explored:
        result = SearchResult(
            result.algorithm, result.start, result.goal, result.path,
            result.path_cost, (), result.time_ms,
        )
    worker = f"{os.getpid()}:{threading.current_thread().name}"
    return PlanOutcome(task.agent_id, result, nodes, env_version, worker)


# --------------------------------------------------------------------------- #
# Process-worker state (one private grid per worker process)
# --------------------------------------------------------------------------- #
_worker_env: GridEnvironment | None = None
_worker_version: int = -1
_worker_barrier = None  # multiprocessing.Barrier shared by the pool's workers


def _init_process_worker(snapshot: EnvSnapshot, barrier) -> None:
    global _worker_env, _worker_version, _worker_barrier
    _worker_env = snapshot.build()
    _worker_version = snapshot.version
    _worker_barrier = barrier


def _plan_in_process(task: PlanTask) -> PlanOutcome:
    assert _worker_env is not None, "worker not initialised"
    return plan_one(_worker_env, task, _worker_version)


def _rendezvous(_: int) -> int:
    """Block until every worker of the pool is running this function.

    A worker waiting here cannot take another task, so ``workers`` of these
    tasks force ``workers`` distinct processes to start (synchronization with
    a barrier).
    """
    _worker_barrier.wait(timeout=60)
    return os.getpid()


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #
def plan_sequential(snapshot: EnvSnapshot, tasks: Iterable[PlanTask]) -> list[PlanOutcome]:
    env = snapshot.build()
    return [plan_one(env, t, snapshot.version) for t in tasks]


def make_thread_pool(workers: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="planner")


def make_process_pool(workers: int, snapshot: EnvSnapshot) -> ProcessPoolExecutor:
    """Process pool whose workers each build the snapshot once. Uses 'spawn'
    explicitly (the macOS default) so behaviour is the same on every OS."""
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(workers)
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_process_worker,
        initargs=(snapshot, barrier),
    )
    pool.workers = workers  # remembered for warm_up
    return pool


def plan_threaded(
    snapshot: EnvSnapshot, tasks: list[PlanTask], workers: int = 4,
    pool: ThreadPoolExecutor | None = None,
) -> list[PlanOutcome]:
    """Threads share one read-only grid built from the snapshot.

    Pass ``pool`` to reuse warm threads; otherwise a pool is created and shut
    down inside the call (cold start).
    """
    env = snapshot.build()
    own = pool is None
    pool = pool or make_thread_pool(workers)
    try:
        futures = [pool.submit(plan_one, env, t, snapshot.version) for t in tasks]
        return [f.result() for f in futures]  # re-raises worker exceptions here
    finally:
        if own:
            pool.shutdown(wait=True)


def plan_processes(
    snapshot: EnvSnapshot, tasks: list[PlanTask], workers: int = 4,
    pool: ProcessPoolExecutor | None = None,
) -> list[PlanOutcome]:
    """Processes each hold a private grid. ``pool`` must have been created with
    ``make_process_pool`` for the same snapshot (checked via the version)."""
    own = pool is None
    pool = pool or make_process_pool(workers, snapshot)
    try:
        chunk = max(1, len(tasks) // (workers * 4))  # fewer, larger messages
        outcomes = list(pool.map(_plan_in_process, tasks, chunksize=chunk))
        if any(o.env_version != snapshot.version for o in outcomes):
            raise RuntimeError("Process pool was initialised with a different snapshot.")
        return outcomes
    finally:
        if own:
            pool.shutdown(wait=True)


def warm_up(pool: Executor, workers: int) -> set[int] | set[str]:
    """Start every worker before timing (pools create workers lazily).

    Each of ``workers`` tasks waits at a barrier until all have arrived, so
    every worker must be running at once. Returns the worker process ids
    (process pool) or thread names (thread pool).
    """
    if isinstance(pool, ProcessPoolExecutor):
        if getattr(pool, "workers", None) != workers:
            raise ValueError("warm_up needs a pool from make_process_pool with this many workers")
        return set(pool.map(_rendezvous, range(workers)))
    barrier = threading.Barrier(workers)

    def meet(_: int) -> str:
        barrier.wait(timeout=60)
        return threading.current_thread().name

    return set(pool.map(meet, range(workers)))


STRATEGIES = {
    "sequential": lambda snap, tasks, workers: plan_sequential(snap, tasks),
    "threads": plan_threaded,
    "processes": plan_processes,
}


def apply_outcomes(agents: dict, outcomes: list[PlanOutcome]) -> tuple[list[str], list[str]]:
    """Apply results on the main thread. Returns (applied ids, rejected stale ids).

    ``agents`` maps agent id -> Agent. Each outcome goes to the agent with the
    same id; ``Agent.adopt_plan`` rejects it if the environment, start or goal
    changed after the snapshot was taken.
    """
    applied, stale = [], []
    for outcome in outcomes:
        agent = agents[outcome.agent_id]
        if agent.adopt_plan(outcome.result, outcome.env_version):
            applied.append(outcome.agent_id)
        else:
            stale.append(outcome.agent_id)
    return applied, stale
