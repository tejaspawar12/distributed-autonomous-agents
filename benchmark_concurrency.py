"""Experiment: sequential vs thread-pool vs process-pool path planning.

Usage:
    python benchmark_concurrency.py                 # 8 workers, 3 repeats
    python benchmark_concurrency.py --workers 4 --repeats 5

Planning N independent agents on one 100x100 map (10% obstacles, seed 1).
Every strategy gets the same immutable snapshot and the same tasks; returned
paths are checked to be identical to the sequential ones.

  cold  = create the pool, plan, shut the pool down (includes worker startup)
  warm  = reuse a pool whose workers are already running

CPU utilisation = CPU seconds / wall seconds (1.0 = one core busy). Child
process CPU and peak memory are only visible to the OS accounting after the
children exit, so they are reported for cold process runs only.
"""

from __future__ import annotations

import argparse
import os
import pickle
import platform
import random
import resource
import statistics
import sys
import sysconfig
import time

from gridworld.concurrency import (
    EnvSnapshot,
    PlanTask,
    make_process_pool,
    make_thread_pool,
    plan_one,
    plan_processes,
    plan_sequential,
    plan_threaded,
    warm_up,
)
from gridworld.environment import GridEnvironment
from gridworld.multi_agent_evaluation import _component

AGENT_COUNTS = (1, 5, 10, 25, 50, 100, 200)


def build_workload(n_agents: int, algorithm: str, size: int = 100, seed: int = 1):
    env = GridEnvironment(size, size)
    env.generate_random_obstacles(0.10, seed=seed)
    free = [(r, c) for r in range(size) for c in range(size) if env.is_free((r, c))]
    region = _component(env, free[0])
    cells = random.Random(seed).sample(region, 2 * n_agents)
    tasks = [PlanTask(f"A{i + 1}", s, g, algorithm)
             for i, (s, g) in enumerate(zip(cells[:n_agents], cells[n_agents:]))]
    return env, EnvSnapshot.from_env(env), tasks


def timed(fn, repeats: int) -> tuple[float, list]:
    """Median wall time (ms) over repeats, plus the last result."""
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), result


def paths(outcomes) -> dict:
    return {o.agent_id: o.result.path for o in outcomes}


def child_usage():
    return resource.getrusage(resource.RUSAGE_CHILDREN)


def maxrss_mb(usage) -> float:
    # ru_maxrss is bytes on macOS, kilobytes on Linux.
    scale = 1 if sys.platform == "darwin" else 1024
    return usage.ru_maxrss * scale / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrency experiment for path planning.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--algorithm", default="Dijkstra", choices=["BFS", "Dijkstra", "A*"])
    args = parser.parse_args()
    W, R = args.workers, args.repeats

    gil_build = "free-threaded" if sysconfig.get_config_var("Py_GIL_DISABLED") else "standard (GIL)"
    gil_on = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    print(f"Python {platform.python_version()} [{gil_build} build, GIL enabled at runtime: {gil_on}] "
          f"on {platform.platform()}, {os.cpu_count()} logical CPUs")
    print(f"Workload: {args.algorithm} on 100x100, 10% obstacles; workers={W}; "
          f"median of {R} repeats; start method: spawn\n")

    # ---- Serialisation cost --------------------------------------------------
    env, snap, tasks = build_workload(200, args.algorithm)
    full = plan_one(env, tasks[0], snap.version, keep_explored=True)
    slim = plan_one(env, tasks[0], snap.version)
    print("## Serialisation (pickle)\n")
    print("| Object | Bytes | Pickle+unpickle (µs) |\n|---|---:|---:|")
    for name, obj in [("environment snapshot (sent once per worker)", snap),
                      ("one task", tasks[0]),
                      ("one result, explored list omitted (what is sent)", slim),
                      ("one result with explored list (not sent)", full)]:
        data = pickle.dumps(obj)
        t0 = time.perf_counter()
        for _ in range(200):
            pickle.loads(pickle.dumps(obj))
        us = (time.perf_counter() - t0) / 200 * 1e6
        print(f"| {name} | {len(data):,} | {us:.1f} |")

    # ---- Pool startup ---------------------------------------------------------
    print("\n## Pool startup (create + start all workers + shut down)\n")
    print("| Pool | Median ms |\n|---|---:|")

    def start_threads():
        with make_thread_pool(W) as pool:
            warm_up(pool, W)

    def start_processes():
        with make_process_pool(W, snap) as pool:
            warm_up(pool, W)

    print(f"| {W} threads | {timed(start_threads, R)[0]:.2f} |")
    print(f"| {W} processes (spawn, import, build grid) | {timed(start_processes, R)[0]:.1f} |")

    # ---- Scaling with agent count --------------------------------------------
    print(f"\n## Scaling with agent count ({W} workers)\n")
    print("| Agents | Sequential ms | Threads warm ms | Threads cold ms | Processes warm ms "
          "| Processes cold ms | Speedup threads (warm) | Speedup processes (warm/cold) "
          "| Sequential plans/s | Identical paths |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    tpool = make_thread_pool(W)
    warm_up(tpool, W)
    for n in AGENT_COUNTS:
        env, snap, tasks = build_workload(n, args.algorithm)
        ppool = make_process_pool(W, snap)
        warm_up(ppool, W)
        plan_processes(snap, tasks, W, ppool)  # first real batch: imports, caches
        seq_ms, seq = timed(lambda: plan_sequential(snap, tasks), R)
        tw_ms, tw = timed(lambda: plan_threaded(snap, tasks, W, tpool), R)
        tc_ms, tc = timed(lambda: plan_threaded(snap, tasks, W), R)
        pw_ms, pw = timed(lambda: plan_processes(snap, tasks, W, ppool), R)
        pc_ms, pc = timed(lambda: plan_processes(snap, tasks, W), R)
        ppool.shutdown()
        same = all(paths(x) == paths(seq) for x in (tw, tc, pw, pc))
        print(f"| {n} | {seq_ms:.1f} | {tw_ms:.1f} | {tc_ms:.1f} | {pw_ms:.1f} | {pc_ms:.1f} | "
              f"{seq_ms / tw_ms:.2f}x | {seq_ms / pw_ms:.2f}x / {seq_ms / pc_ms:.2f}x | "
              f"{n / (seq_ms / 1000):,.0f} | {'yes' if same else 'NO'} |")
    tpool.shutdown()

    # ---- Worker count sweep ---------------------------------------------------
    n = AGENT_COUNTS[-1]
    env, snap, tasks = build_workload(n, args.algorithm)
    seq_ms, seq = timed(lambda: plan_sequential(snap, tasks), R)
    print(f"\n## Worker sweep ({n} agents, warm pools; sequential = {seq_ms:.1f} ms)\n")
    print("| Workers | Threads ms | Threads speedup | Processes ms | Processes speedup |")
    print("|---:|---:|---:|---:|---:|")
    for w in (1, 2, 4, 8, 16):
        with make_thread_pool(w) as tp, make_process_pool(w, snap) as pp:
            warm_up(tp, w)
            warm_up(pp, w)
            plan_processes(snap, tasks, w, pp)
            t_ms, t_out = timed(lambda: plan_threaded(snap, tasks, w, tp), R)
            p_ms, p_out = timed(lambda: plan_processes(snap, tasks, w, pp), R)
        assert paths(t_out) == paths(seq) == paths(p_out)
        print(f"| {w} | {t_ms:.1f} | {seq_ms / t_ms:.2f}x | {p_ms:.1f} | {seq_ms / p_ms:.2f}x |")

    # ---- CPU utilisation and memory ------------------------------------------
    print(f"\n## CPU utilisation and memory ({n} agents, {W} workers)\n")
    print("| Strategy | Wall ms | CPU s (main) | CPU s (children) | CPU / wall | "
          "Peak RSS main MB | Peak RSS child MB |\n|---|---:|---:|---:|---:|---:|---:|")
    for name, fn in [("sequential", lambda: plan_sequential(snap, tasks)),
                     ("threads (cold)", lambda: plan_threaded(snap, tasks, W)),
                     ("processes (cold)", lambda: plan_processes(snap, tasks, W))]:
        c0, ch0 = time.process_time(), child_usage()
        t0 = time.perf_counter()
        fn()
        wall = time.perf_counter() - t0
        cpu_main = time.process_time() - c0
        ch1 = child_usage()
        cpu_child = (ch1.ru_utime + ch1.ru_stime) - (ch0.ru_utime + ch0.ru_stime)
        child_rss = f"{maxrss_mb(ch1):.0f}" if name.startswith("processes") else "—"
        print(f"| {name} | {wall * 1000:.1f} | {cpu_main:.3f} | "
              f"{cpu_child:.3f} | {(cpu_main + cpu_child) / wall:.2f} | "
              f"{maxrss_mb(resource.getrusage(resource.RUSAGE_SELF)):.0f} | {child_rss} |")


if __name__ == "__main__":  # required: 'spawn' re-imports this module in every worker
    main()
