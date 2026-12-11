"""Tests for the concurrency experiment harness (threads and processes)."""

import multiprocessing
import unittest

from gridworld.agent import AgentState
from gridworld.concurrency import (
    EnvSnapshot,
    PlanTask,
    apply_outcomes,
    make_process_pool,
    make_thread_pool,
    plan_one,
    plan_processes,
    plan_sequential,
    plan_threaded,
    warm_up,
)
from gridworld.environment import GridEnvironment, InvalidPositionError
from gridworld.simulation import Simulation


def workload():
    env = GridEnvironment(20, 20)
    env.generate_random_obstacles(0.15, seed=4)
    cells = [(r, c) for r in range(20) for c in range(20) if env.is_free((r, c))]
    tasks = [PlanTask(f"A{i}", cells[i], cells[-1 - i], algo)
             for i, algo in zip(range(12), ["BFS", "Dijkstra", "A*"] * 4)]
    return env, tasks


def by_id(outcomes):
    return {o.agent_id: (o.result.path, o.result.path_cost, o.nodes_explored) for o in outcomes}


class TestSnapshot(unittest.TestCase):
    def test_snapshot_is_immutable_and_independent(self) -> None:
        env, _ = workload()
        snap = EnvSnapshot.from_env(env)
        with self.assertRaises(Exception):
            snap.rows = 5  # frozen dataclass
        built = snap.build()
        built.add_obstacle((0, 0)) if built.is_free((0, 0)) else built.remove_obstacle((0, 0))
        self.assertEqual(EnvSnapshot.from_env(env), snap)  # live env untouched
        self.assertEqual(snap.build().to_matrix(), env.to_matrix())

    def test_planning_does_not_modify_live_environment(self) -> None:
        env, tasks = workload()
        before = (env.to_matrix(), env.version)
        snap = EnvSnapshot.from_env(env)
        plan_sequential(snap, tasks)
        plan_threaded(snap, tasks, workers=3)
        plan_processes(snap, tasks, workers=2)
        self.assertEqual(before, (env.to_matrix(), env.version))


class TestStrategies(unittest.TestCase):
    def test_threads_and_processes_match_sequential(self) -> None:
        env, tasks = workload()
        snap = EnvSnapshot.from_env(env)
        expected = by_id(plan_sequential(snap, tasks))
        self.assertEqual(by_id(plan_threaded(snap, tasks, workers=4)), expected)
        self.assertEqual(by_id(plan_processes(snap, tasks, workers=2)), expected)

    def test_results_associated_with_correct_agent(self) -> None:
        env, tasks = workload()
        snap = EnvSnapshot.from_env(env)
        for outcomes in (plan_threaded(snap, tasks, 4), plan_processes(snap, tasks, 2)):
            by_agent = {o.agent_id: o for o in outcomes}
            self.assertEqual(sorted(by_agent), sorted(t.agent_id for t in tasks))
            for t in tasks:
                r = by_agent[t.agent_id].result
                self.assertEqual((r.start, r.goal, r.algorithm), (t.start, t.goal, t.algorithm))

    def test_work_is_distributed_to_worker_processes(self) -> None:
        env, tasks = workload()
        snap = EnvSnapshot.from_env(env)
        with make_process_pool(2, snap) as pool:
            pids = warm_up(pool, 2)
            outcomes = plan_processes(snap, tasks * 4, 2, pool)
        self.assertEqual(len(pids), 2)
        workers = {int(o.worker.split(":")[0]) for o in outcomes}
        self.assertTrue(workers <= pids)
        self.assertNotIn(multiprocessing.current_process().pid, workers)

    def test_errors_propagate_from_workers(self) -> None:
        env, tasks = workload()
        snap = EnvSnapshot.from_env(env)
        bad = tasks[:3] + [PlanTask("bad", (99, 99), (0, 0))]
        with self.assertRaises(InvalidPositionError):
            plan_threaded(snap, bad, workers=2)
        with self.assertRaises(InvalidPositionError):
            plan_processes(snap, bad, workers=2)

    def test_warm_up_starts_every_worker(self) -> None:
        env, _ = workload()
        snap = EnvSnapshot.from_env(env)
        with make_process_pool(3, snap) as pool:
            self.assertEqual(len(warm_up(pool, 3)), 3)
        with make_thread_pool(4) as pool:
            self.assertEqual(len(warm_up(pool, 4)), 4)

    def test_pools_shut_down_cleanly(self) -> None:
        env, tasks = workload()
        snap = EnvSnapshot.from_env(env)
        plan_processes(snap, tasks, workers=2)  # own pool: created and shut down inside
        self.assertEqual(multiprocessing.active_children(), [])
        pool = make_thread_pool(2)
        plan_threaded(snap, tasks, 2, pool)
        pool.shutdown(wait=True)
        with self.assertRaises(RuntimeError):
            pool.submit(print)  # a shut-down executor refuses new work

    def test_explored_list_omitted_by_default(self) -> None:
        env, tasks = workload()
        slim = plan_one(env, tasks[0], env.version)
        full = plan_one(env, tasks[0], env.version, keep_explored=True)
        self.assertEqual(slim.result.explored, ())
        self.assertEqual(slim.nodes_explored, full.result.nodes_explored)
        self.assertEqual(slim.result.path, full.result.path)


class TestApplyingResults(unittest.TestCase):
    def _sim(self):
        env = GridEnvironment(10, 10)
        sim = Simulation(env)
        sim.add_agent((0, 0), (9, 9))
        sim.add_agent((0, 9), (9, 0))
        tasks = [PlanTask(a.agent_id, a.position, a.goal) for a in sim.agents]
        return sim, tasks

    def test_fresh_results_applied(self) -> None:
        sim, tasks = self._sim()
        outcomes = plan_threaded(EnvSnapshot.from_env(sim.env), tasks, 2)
        applied, stale = apply_outcomes({a.agent_id: a for a in sim.agents}, outcomes)
        self.assertEqual((sorted(applied), stale), (["A1", "A2"], []))
        self.assertTrue(all(a.state is AgentState.READY for a in sim.agents))

    def test_stale_results_rejected(self) -> None:
        sim, tasks = self._sim()
        snap = EnvSnapshot.from_env(sim.env)
        outcomes = plan_processes(snap, tasks, 2)
        sim.add_obstacle((5, 5))  # environment changes while workers were planning
        applied, stale = apply_outcomes({a.agent_id: a for a in sim.agents}, outcomes)
        self.assertEqual((applied, sorted(stale)), ([], ["A1", "A2"]))
        self.assertTrue(all(a.state is AgentState.IDLE for a in sim.agents))

    def test_result_for_moved_agent_rejected(self) -> None:
        sim, tasks = self._sim()
        outcomes = plan_sequential(EnvSnapshot.from_env(sim.env), tasks)
        sim.plan(["A1"])
        sim.tick()  # A1 moved after its task was created
        sim.get("A1").invalidate_plan()
        applied, stale = apply_outcomes({a.agent_id: a for a in sim.agents}, outcomes)
        self.assertEqual((applied, stale), (["A2"], ["A1"]))


if __name__ == "__main__":
    unittest.main()
