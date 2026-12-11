"""Tests for the multi-agent Simulation: lifecycle, ticks, collisions, invariants.

Expected outcomes of the small conflict scenarios are worked out by hand in
the comments, independently of the implementation.
"""

import random
import unittest

from gridworld.agent import AgentError, AgentState
from gridworld.environment import GridEnvironment
from gridworld.scheduling import SchedulingPolicy
from gridworld.simulation import (
    ConflictKind,
    Simulation,
    SimulationError,
    SimulationStatus,
    _wait_for_cycles,
    find_violations,
)


def corridor(length: int) -> GridEnvironment:
    """2 x length grid whose second row is wall: a one-cell-wide corridor on row 0."""
    env = GridEnvironment(2, length)
    for c in range(length):
        env.add_obstacle((1, c))
    return env


def run(sim: Simulation, max_ticks: int = 500) -> list:
    results = []
    while len(results) < max_ticks:
        r = sim.tick()
        results.append(r)
        if r.status is not SimulationStatus.RUNNING:
            break
    return results


def kinds(result) -> list[tuple[str, ConflictKind]]:
    return [(r.agent_id, r.kind) for r in result.rejections]


class TestAgentManagement(unittest.TestCase):
    def setUp(self) -> None:
        self.env = GridEnvironment(6, 6)
        self.env.add_obstacle((3, 3))
        self.sim = Simulation(self.env)

    def test_auto_ids_unique_and_never_reused(self) -> None:
        a = self.sim.add_agent((0, 0))
        b = self.sim.add_agent((0, 1))
        self.assertEqual((a.agent_id, b.agent_id), ("A1", "A2"))
        self.sim.remove_agent("A2")
        c = self.sim.add_agent((0, 2))
        self.assertEqual(c.agent_id, "A3")
        self.assertEqual(self.sim.agent_ids, ("A1", "A3"))

    def test_explicit_ids(self) -> None:
        self.sim.add_agent((0, 0), agent_id="A2")
        self.assertEqual(self.sim.add_agent((0, 1)).agent_id, "A1")
        self.assertEqual(self.sim.add_agent((0, 2)).agent_id, "A3")  # skips taken A2
        with self.assertRaises(SimulationError):
            self.sim.add_agent((0, 3), agent_id="A1")

    def test_independent_instances(self) -> None:
        a = self.sim.add_agent((0, 0), (0, 5), algorithm="BFS")
        b = self.sim.add_agent((5, 0), (5, 5), algorithm="Dijkstra")
        self.sim.plan(["A1"])
        self.assertEqual(a.state, AgentState.READY)
        self.assertEqual(b.state, AgentState.IDLE)
        self.assertEqual(a.last_result.algorithm, "BFS")
        self.sim.plan(["A2"])
        self.assertEqual(b.last_result.algorithm, "Dijkstra")

    def test_rejects_duplicate_and_invalid_positions(self) -> None:
        self.sim.add_agent((0, 0), (5, 5))
        with self.assertRaises(SimulationError):
            self.sim.add_agent((0, 0))  # same cell
        with self.assertRaises(SimulationError):
            self.sim.add_agent((1, 1), (5, 5))  # same goal
        with self.assertRaises(AgentError):
            self.sim.add_agent((6, 0))  # outside
        with self.assertRaises(AgentError):
            self.sim.add_agent((3, 3))  # obstacle
        with self.assertRaises(AgentError):
            self.sim.add_agent((1, 1), (3, 3))  # goal on obstacle
        with self.assertRaises(AgentError):
            self.sim.add_agent((1, 1), algorithm="DFS")
        self.assertEqual(len(self.sim.agents), 1)

    def test_start_of_moved_agent_stays_reserved(self) -> None:
        self.sim.add_agent((0, 0), (0, 5))
        self.sim.plan()
        self.sim.tick()  # A1 leaves (0, 0)
        with self.assertRaises(SimulationError):
            self.sim.add_agent((0, 0))  # resetting A1 would then collide

    def test_remove_and_unknown(self) -> None:
        self.sim.add_agent((0, 0))
        self.sim.remove_agent("A1")
        self.assertEqual(self.sim.agents, ())
        with self.assertRaises(SimulationError):
            self.sim.remove_agent("A1")
        with self.assertRaises(SimulationError):
            self.sim.get("nope")

    def test_individual_goal_and_algorithm(self) -> None:
        self.sim.add_agent((0, 0), (5, 5))
        self.sim.add_agent((0, 1))
        self.sim.set_goal("A2", (5, 4))
        self.assertEqual(self.sim.get("A2").goal, (5, 4))
        with self.assertRaises(SimulationError):
            self.sim.set_goal("A2", (5, 5))  # A1's goal
        self.sim.set_goal("A1", (5, 5))  # re-setting own goal is fine
        self.sim.set_algorithm("A2", "BFS")
        self.assertEqual(self.sim.get("A2").algorithm, "BFS")
        with self.assertRaises(AgentError):
            self.sim.set_algorithm("A2", "DFS")

    def test_plan_skips_agents_without_goal(self) -> None:
        self.sim.add_agent((0, 0), (5, 5))
        self.sim.add_agent((0, 1))
        results = self.sim.plan()
        self.assertEqual(list(results), ["A1"])

    def test_individual_and_global_reset(self) -> None:
        self.sim.add_agent((0, 0), (0, 5))
        self.sim.add_agent((5, 0), (5, 5))
        self.sim.plan()
        run(self.sim)
        self.sim.reset_agent("A1")
        self.assertEqual(self.sim.get("A1").position, (0, 0))
        self.assertEqual(self.sim.get("A2").position, (5, 5))
        self.sim.reset()
        self.assertEqual([a.position for a in self.sim.agents], [(0, 0), (5, 0)])
        self.assertEqual((self.sim.tick_count, self.sim.stats.moves), (0, 0))
        self.assertTrue(all(a.state is AgentState.IDLE for a in self.sim.agents))

    def test_reset_agent_rejected_when_start_occupied(self) -> None:
        # A1 leaves its start (0,0); A2's goal is (0,0) (goals only need to be
        # distinct from other goals), so A2 walks onto A1's start.
        sim = Simulation(GridEnvironment(3, 3))
        sim.add_agent((0, 0), (0, 2))
        sim.plan()
        sim.tick()  # A1 -> (0,1)
        sim.add_agent((1, 0), (0, 0))
        sim.plan(["A2"])
        sim.tick()  # A1 -> (0,2), A2 -> (0,0)
        self.assertEqual(sim.get("A2").position, (0, 0))
        with self.assertRaises(SimulationError):
            sim.reset_agent("A1")
        self.assertEqual(sim.get("A1").position, (0, 2))  # unchanged
        sim.reset()  # global reset is safe: starts are distinct
        self.assertEqual([a.position for a in sim.agents], [(0, 0), (1, 0)])


class TestIndependentMovement(unittest.TestCase):
    def test_parallel_lanes_move_every_tick(self) -> None:
        sim = Simulation(GridEnvironment(5, 8))
        for row in (0, 2, 4):
            sim.add_agent((row, 0), (row, 7))
        sim.plan()
        results = run(sim)
        self.assertEqual(len(results), 7)  # makespan = path length
        for r in results:
            self.assertEqual(r.rejections, ())
        self.assertEqual(results[-1].status, SimulationStatus.COMPLETED)
        self.assertEqual(sim.stats.moves, 21)
        self.assertEqual(sim.stats.rejected_proposals, 0)
        self.assertTrue(all(a.state is AgentState.ARRIVED for a in sim.agents))

    def test_agent_movement_does_not_change_environment_version(self) -> None:
        env = GridEnvironment(4, 4)
        sim = Simulation(env)
        sim.add_agent((0, 0), (3, 3))
        sim.plan()
        before = env.version
        run(sim)
        self.assertEqual(env.version, before)


class TestCollisions(unittest.TestCase):
    def test_two_way_vertex_conflict(self) -> None:
        # 3x3. A1 (1,0)->(1,2) and A2 (0,1)->(2,1) both need (1,1) on tick 1.
        # Tick 1: A1 (higher priority) enters; A2 VERTEX-rejected.
        # Tick 2: A1 -> (1,2) arrives; A2 -> (1,1) is still held by A1 (moving) -> FOLLOWING.
        # Tick 3: A2 enters (1,1).  Tick 4: A2 -> (2,1) arrives.
        sim = Simulation(GridEnvironment(3, 3))
        sim.add_agent((1, 0), (1, 2))
        sim.add_agent((0, 1), (2, 1))
        sim.plan()
        results = run(sim)
        self.assertEqual(kinds(results[0]), [("A2", ConflictKind.VERTEX)])
        self.assertEqual(results[0].rejections[0].blocker, "A1")
        self.assertEqual(kinds(results[1]), [("A2", ConflictKind.FOLLOWING)])
        self.assertEqual(len(results), 4)
        self.assertEqual(results[-1].status, SimulationStatus.COMPLETED)
        s = sim.stats
        self.assertEqual((s.vertex_conflicts, s.following_conflicts, s.rejected_proposals), (1, 1, 2))
        self.assertEqual((sim.get("A1").waiting_ticks, sim.get("A2").waiting_ticks), (0, 2))
        self.assertEqual(s.moves, 4)

    def _plus(self, n_agents: int) -> Simulation:
        # 5x5 open grid; agents adjacent to the centre (2,2), each heading
        # straight through it to the far side (straight line = only shortest path).
        sim = Simulation(GridEnvironment(5, 5))
        specs = [((2, 1), (2, 4)), ((2, 3), (2, 0)), ((1, 2), (4, 2)), ((3, 2), (0, 2))]
        for start, goal in specs[:n_agents]:
            sim.add_agent(start, goal)
        sim.plan()
        return sim

    def test_three_and_four_way_vertex_conflict(self) -> None:
        for n in (3, 4):
            with self.subTest(agents=n):
                sim = self._plus(n)
                r = sim.tick()
                # Everyone proposes the centre: one conflict, n-1 losers, A1 wins.
                self.assertEqual([m.agent_id for m in r.moves], ["A1"])
                self.assertEqual(sim.get("A1").position, (2, 2))
                self.assertEqual(sim.stats.vertex_conflicts, 1)
                self.assertEqual(len(r.rejections), n - 1)
                self.assertTrue(all(x.kind is ConflictKind.VERTEX and x.blocker == "A1"
                                    for x in r.rejections))

    def test_circular_dependency_after_intersection(self) -> None:
        # Continuing the 4-way case: A1 in the centre wants (2,3) where A2 waits
        # wanting the centre -> EDGE conflict; A3/A4 wait for A1 (FOLLOWING).
        # Nobody can move: STUCK, with the circular wait (A1, A2).
        sim = self._plus(4)
        sim.tick()
        r = sim.tick()
        self.assertEqual(r.moves, ())
        self.assertEqual(r.status, SimulationStatus.STUCK)
        self.assertEqual(r.circular_waits, (("A1", "A2"),))
        self.assertEqual(dict(kinds(r)), {
            "A1": ConflictKind.EDGE, "A2": ConflictKind.EDGE,
            "A3": ConflictKind.FOLLOWING, "A4": ConflictKind.FOLLOWING,
        })

    def test_head_on_swap_rejected(self) -> None:
        # Corridor of 6: A1 0->5, A2 5->0. After 2 ticks they are adjacent at
        # 2 and 3 and each wants the other's cell: EDGE conflict, STUCK.
        sim = Simulation(corridor(6))
        sim.add_agent((0, 0), (0, 5))
        sim.add_agent((0, 5), (0, 0))
        sim.plan()
        results = run(sim)
        self.assertEqual(len(results), 3)
        self.assertEqual([a.position for a in sim.agents], [(0, 2), (0, 3)])
        self.assertEqual(kinds(results[-1]), [("A1", ConflictKind.EDGE), ("A2", ConflictKind.EDGE)])
        self.assertEqual(sim.stats.edge_conflicts, 1)  # one pair
        self.assertEqual(results[-1].circular_waits, (("A1", "A2"),))
        self.assertEqual(sim.status, SimulationStatus.STUCK)

    def test_head_on_odd_gap_vertex_then_edge(self) -> None:
        # Corridor of 5: after tick 1 they are at 1 and 3; both want 2 (VERTEX,
        # A1 wins); then A1 at 2 and A2 at 3 want to swap (EDGE).
        sim = Simulation(corridor(5))
        sim.add_agent((0, 0), (0, 4))
        sim.add_agent((0, 4), (0, 0))
        sim.plan()
        results = run(sim)
        self.assertEqual(kinds(results[1]), [("A2", ConflictKind.VERTEX)])
        self.assertEqual({k for _, k in kinds(results[2])}, {ConflictKind.EDGE})
        self.assertEqual([a.position for a in sim.agents], [(0, 2), (0, 3)])

    def test_stationary_agent_blocks(self) -> None:
        # A2 has no goal (idle) and sits in the corridor: A1 can never pass.
        sim = Simulation(corridor(3), block_threshold=3)
        sim.add_agent((0, 0), (0, 2))
        sim.add_agent((0, 1))
        sim.plan()
        r = sim.tick()
        self.assertEqual(kinds(r), [("A1", ConflictKind.OCCUPIED)])
        self.assertEqual(r.status, SimulationStatus.STUCK)
        self.assertEqual(r.circular_waits, ())  # blocked, but not a circular wait
        for _ in range(5):
            sim.tick()
        a1 = sim.get("A1")
        self.assertEqual(a1.position, (0, 0))
        self.assertEqual((a1.waiting_ticks, a1.consecutive_waits), (6, 6))
        self.assertTrue(a1.is_waiting)
        self.assertIn("occupied by stationary A2", a1.last_blocked_reason)
        self.assertEqual(sim.stats.prolonged_block_events, 1)  # counted once, at threshold
        self.assertEqual(sim.counts()["prolonged"], 1)

    def test_arrived_agent_keeps_occupying(self) -> None:
        # A1 arrives at (0,1), which lies on A2's only route: A2 is blocked forever.
        sim = Simulation(corridor(4))
        sim.add_agent((0, 0), (0, 1))
        sim.add_agent((0, 3), (0, 0))
        sim.plan()
        results = run(sim)
        a1, a2 = sim.agents
        self.assertEqual(a1.state, AgentState.ARRIVED)
        self.assertEqual(a1.position, (0, 1))
        self.assertEqual(a2.position, (0, 2))
        self.assertEqual(kinds(results[-1]), [("A2", ConflictKind.OCCUPIED)])
        self.assertEqual(sim.status, SimulationStatus.STUCK)

    def test_following_rejected_then_queue_advances(self) -> None:
        # Corridor of 5: A1 at 1 -> 4, A2 at 0 -> 3 (directly behind).
        # Tick 1: A1 -> 2; A2 -> 1 is FOLLOWING (A1 is leaving it): rejected.
        # Tick 2: A1 -> 3, A2 -> 1.  Tick 3: A1 -> 4 (arrives), A2 -> 2.
        # Tick 4: A2 -> 3 (arrives).  The conservative rule costs A2 one tick.
        sim = Simulation(corridor(5))
        sim.add_agent((0, 1), (0, 4))
        sim.add_agent((0, 0), (0, 3))
        sim.plan()
        results = run(sim)
        self.assertEqual(kinds(results[0]), [("A2", ConflictKind.FOLLOWING)])
        self.assertEqual(len(results), 4)
        self.assertEqual([len(r.moves) for r in results], [1, 2, 2, 1])
        self.assertEqual(sim.get("A2").waiting_ticks, 1)
        self.assertEqual(sim.status, SimulationStatus.COMPLETED)

    def test_four_agent_rotation_cycle_is_detected(self) -> None:
        # 2x2 block full of agents, each heading to the next cell clockwise.
        env = GridEnvironment(2, 2)
        sim = Simulation(env)
        # Each agent's goal is the next cell clockwise; goals are distinct.
        sim.add_agent((0, 0), (0, 1))
        sim.add_agent((0, 1), (1, 1))
        sim.add_agent((1, 1), (1, 0))
        sim.add_agent((1, 0), (0, 0))
        sim.plan()
        r = sim.tick()
        # A full rotation would be collision-free, but every target is held by
        # an agent that is itself moving: all FOLLOWING, nobody moves.
        self.assertEqual(r.moves, ())
        self.assertTrue(all(x.kind is ConflictKind.FOLLOWING for x in r.rejections))
        self.assertEqual(r.circular_waits, (("A1", "A2", "A3", "A4"),))
        self.assertEqual(r.status, SimulationStatus.STUCK)

    def test_wait_for_cycle_helper(self) -> None:
        self.assertEqual(_wait_for_cycles({}), [])
        self.assertEqual(_wait_for_cycles({"a": "b", "b": "c"}), [])
        self.assertEqual(_wait_for_cycles({"b": "c", "c": "a", "a": "b"}), [("a", "b", "c")])
        self.assertEqual(
            _wait_for_cycles({"x": "a", "a": "b", "b": "a", "p": "q", "q": "p"}),
            [("a", "b"), ("p", "q")],
        )

    def test_near_boundaries_and_obstacles(self) -> None:
        # Agents hugging the border and an obstacle column never leave the grid
        # or enter obstacles (invariants are checked inside every tick).
        env = GridEnvironment(4, 4)
        env.add_obstacle((1, 1))
        env.add_obstacle((2, 1))
        sim = Simulation(env)
        sim.add_agent((0, 0), (3, 0))
        sim.add_agent((3, 3), (0, 3))
        sim.add_agent((0, 2), (3, 2))
        sim.plan()
        results = run(sim)
        self.assertEqual(results[-1].status, SimulationStatus.COMPLETED)
        self.assertEqual(sim.stats.collision_violations, 0)


class TestScheduling(unittest.TestCase):
    def _crossing(self, policy: SchedulingPolicy) -> Simulation:
        # 5x5: A1 (2,0)->(2,4) and A2 (0,2)->(4,2) both reach (2,2) on tick 2,
        # when the round-robin order is rotated by one.
        sim = Simulation(GridEnvironment(5, 5), policy=policy)
        sim.add_agent((2, 0), (2, 4))
        sim.add_agent((0, 2), (4, 2))
        sim.plan()
        sim.tick()
        return sim

    def test_fixed_priority_first_registered_wins(self) -> None:
        sim = self._crossing(SchedulingPolicy.FIXED)
        r = sim.tick()
        self.assertEqual([m.agent_id for m in r.moves], ["A1"])
        self.assertEqual(r.rejections[0].kind, ConflictKind.VERTEX)

    def test_round_robin_rotates_winner(self) -> None:
        sim = self._crossing(SchedulingPolicy.ROUND_ROBIN)
        r = sim.tick()
        self.assertEqual([m.agent_id for m in r.moves], ["A2"])
        self.assertEqual(r.rejections[0].agent_id, "A1")

    def test_policies_differ_only_in_vertex_outcome(self) -> None:
        outcomes = {}
        for policy in SchedulingPolicy:
            sim = self._crossing(policy)
            results = run(sim)
            outcomes[policy] = (sim.stats.moves, sim.stats.vertex_conflicts, len(results) + 1)
        self.assertEqual(outcomes[SchedulingPolicy.FIXED], outcomes[SchedulingPolicy.ROUND_ROBIN])

    def test_deterministic_replay(self) -> None:
        def trace(seed: int, policy: SchedulingPolicy):
            env = GridEnvironment(12, 12)
            env.generate_random_obstacles(0.15, seed=seed)
            sim = Simulation(env, policy=policy)
            rng = random.Random(seed)
            free = [(r, c) for r in range(12) for c in range(12) if env.is_free((r, c))]
            cells = rng.sample(free, 16)
            for start, goal in zip(cells[:8], cells[8:]):
                sim.add_agent(start, goal)
            sim.plan()
            return [(r.moves, r.rejections, r.status) for r in run(sim)]

        for policy in SchedulingPolicy:
            for seed in range(5):
                with self.subTest(policy=policy, seed=seed):
                    self.assertEqual(trace(seed, policy), trace(seed, policy))


class TestEnvironmentEdits(unittest.TestCase):
    def setUp(self) -> None:
        self.env = GridEnvironment(6, 6)
        self.sim = Simulation(self.env)
        self.sim.add_agent((0, 0), (0, 5))
        self.sim.add_agent((5, 0), (5, 5))
        self.sim.plan()

    def test_obstacles_refused_on_reserved_cells(self) -> None:
        self.sim.tick()  # A1 at (0,1); start (0,0) and goal (0,5) still reserved
        for cell in [(0, 1), (0, 0), (0, 5), (5, 1)]:
            with self.subTest(cell=cell):
                with self.assertRaises(SimulationError):
                    self.sim.add_obstacle(cell)
        self.assertEqual(self.env.obstacles(), set())

    def test_edit_invalidates_plans_and_nobody_moves_on_old_plan(self) -> None:
        self.sim.tick()
        positions = [a.position for a in self.sim.agents]
        self.sim.add_obstacle((0, 3))  # on A1's path
        r = self.sim.tick()
        self.assertEqual(r.moves, ())
        self.assertEqual(set(r.invalidated), {"A1", "A2"})  # conservative: all plans
        self.assertEqual([a.position for a in self.sim.agents], positions)
        self.assertTrue(all(a.state is AgentState.IDLE for a in self.sim.agents))
        self.assertEqual(r.status, SimulationStatus.COMPLETED)  # nothing left to run
        self.sim.plan()  # replan around the obstacle from current positions
        results = run(self.sim)
        self.assertEqual(results[-1].status, SimulationStatus.COMPLETED)
        self.assertNotIn((0, 3), [m.target for res in results for m in res.moves])
        self.assertEqual(self.sim.stats.invalidations, 2)

    def test_random_obstacles_avoid_reserved_cells(self) -> None:
        self.sim.tick()
        reserved = self.sim.reserved_cells()
        self.sim.generate_random_obstacles(0.9, seed=3)
        self.assertFalse(reserved & self.env.obstacles())
        self.assertEqual(find_violations(self.env, self.sim.agents), [])

    def test_resize_rejected_if_it_cuts_off_agents(self) -> None:
        with self.assertRaises(SimulationError):
            self.sim.resize(6, 5)  # goals in column 5
        self.assertEqual((self.env.rows, self.env.cols), (6, 6))
        self.sim.resize(8, 8)  # growing is always fine
        self.assertEqual((self.env.rows, self.env.cols), (8, 8))

    def test_direct_environment_corruption_is_detected(self) -> None:
        # Bypassing the simulation's edit API to cover an agent is caught at
        # the start of the next tick instead of being silently simulated.
        self.env.add_obstacle(self.sim.get("A1").position)
        with self.assertRaises(SimulationError):
            self.sim.tick()


class TestRandomizedInvariants(unittest.TestCase):
    """Deterministic randomized simulations; invariants checked after every tick."""

    def test_invariants_hold_across_many_random_runs(self) -> None:
        rng = random.Random(2027)
        totals = {k: 0 for k in ("vertex_conflicts", "edge_conflicts",
                                 "occupied_conflicts", "following_conflicts")}
        for trial in range(120):
            rows, cols = rng.randint(4, 10), rng.randint(4, 10)
            env = GridEnvironment(rows, cols)
            env.generate_random_obstacles(rng.choice([0.0, 0.1, 0.2, 0.3]), seed=rng.randrange(10**6))
            free = [(r, c) for r in range(rows) for c in range(cols) if env.is_free((r, c))]
            n = min(rng.randint(2, 8), len(free) // 2)
            cells = rng.sample(free, 2 * n)
            policy = rng.choice(list(SchedulingPolicy))
            sim = Simulation(env, policy=policy, block_threshold=3)
            for start, goal in zip(cells[:n], cells[n:]):
                sim.add_agent(start, goal, algorithm=rng.choice(["BFS", "Dijkstra", "A*"]))
            sim.plan()
            bound = sum(len(a.remaining_path) for a in sim.agents) + 1

            for t in range(200):
                before = {a.agent_id: a.position for a in sim.agents}
                expected_next = {a.agent_id: a.next_move() for a in sim.agents}
                # Occasionally edit the environment mid-run, then replan.
                edited = False
                if t == 3 and trial % 4 == 0:
                    options = [c for c in free if c not in sim.reserved_cells()]
                    if options:
                        sim.add_obstacle(rng.choice(options))
                        edited = True
                r = sim.tick()
                with self.subTest(trial=trial, tick=r.tick):
                    self.assertEqual(find_violations(env, sim.agents, before), [])
                    for m in r.moves:
                        # every committed move is exactly the agent's planned next cell
                        self.assertEqual(m.target, expected_next[m.agent_id])
                        self.assertTrue(env.is_free(m.target))
                    if edited:
                        self.assertEqual(r.moves, ())  # invalidated plans never execute
                    moved = {m.agent_id for m in r.moves}
                    for a in sim.agents:
                        if a.agent_id not in moved:
                            self.assertEqual(a.position, before[a.agent_id])
                    self.assertEqual(sim.stats.moves, sum(a.steps_taken for a in sim.agents))
                if edited:
                    sim.plan()
                    bound = sum(len(a.remaining_path) for a in sim.agents) + 1 + r.tick
                if sim.status is not SimulationStatus.RUNNING:  # after any replanning
                    break
            # Termination bound: every non-final tick moves somebody.
            self.assertLessEqual(sim.tick_count, bound, f"trial {trial}")
            self.assertNotEqual(sim.status, SimulationStatus.RUNNING)
            self.assertEqual(sim.stats.collision_violations, 0)
            self.assertEqual(sim.stats.static_rejections, 0)
            for k in totals:
                totals[k] += getattr(sim.stats, k)
        # Guard the test itself: the random runs must exercise every conflict kind.
        for k, v in totals.items():
            self.assertGreater(v, 0, f"randomized runs never produced {k}")


if __name__ == "__main__":
    unittest.main()
