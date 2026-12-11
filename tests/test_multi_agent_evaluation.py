"""Tests for multi-agent scenarios, the runner and its metrics."""

import unittest

from gridworld.agent import AgentState
from gridworld.multi_agent_evaluation import (
    MultiAgentResult,
    format_results,
    format_scaling,
    percentile,
    run_repeated,
    run_scenario,
    scenario_congested,
    scenario_dynamic_obstacle,
    scenario_four_way_intersection,
    scenario_head_on,
    scenario_independent,
    scenario_intersection,
    scenario_one_way_bottleneck,
    scenario_random,
    standard_scenarios,
)
from gridworld.scheduling import SchedulingPolicy

FIXED, RR = SchedulingPolicy.FIXED, SchedulingPolicy.ROUND_ROBIN


class TestScenarioGeneration(unittest.TestCase):
    def test_deterministic(self) -> None:
        for make in (standard_scenarios, lambda: [scenario_random(25, 40, seed=2)]):
            a, b = make(), make()
            self.assertEqual(a, b)

    def test_scenarios_are_valid(self) -> None:
        for s in standard_scenarios() + [scenario_random(50, 64, seed=s) for s in (1, 2, 3)]:
            with self.subTest(s.name):
                starts = [a.start for a in s.agents]
                goals = [a.goal for a in s.agents]
                self.assertEqual(len(set(starts)), len(starts))
                self.assertEqual(len(set(goals)), len(goals))
                sim = s.build()  # raises if any position is invalid
                self.assertEqual(len(sim.agents), len(s.agents))

    def test_random_scenario_goals_reachable(self) -> None:
        s = scenario_random(25, 40, seed=5)
        sim = s.build()
        sim.plan()
        self.assertFalse(any(a.state is AgentState.UNREACHABLE for a in sim.agents))

    def test_random_scenario_seed_changes_layout(self) -> None:
        self.assertNotEqual(scenario_random(10, 30, seed=1).obstacles,
                            scenario_random(10, 30, seed=2).obstacles)


class TestScenarioOutcomes(unittest.TestCase):
    """Expected behaviour of each scenario, independent of timing."""

    def test_a_independent_has_no_conflicts(self) -> None:
        r = run_scenario(scenario_independent(), FIXED)
        self.assertEqual((r.outcome, r.arrived, r.makespan), ("COMPLETED", 8, 19))
        self.assertEqual((r.rejected, r.total_wait), (0, 0))
        self.assertEqual(r.total_moves, 8 * 19)

    def test_b_intersection_vertex_conflict(self) -> None:
        # Both reach the centre on tick 5; the loser waits 1 (vertex) + 1 (following).
        r = run_scenario(scenario_intersection(), FIXED)
        self.assertEqual(r.outcome, "COMPLETED")
        self.assertEqual((r.vertex, r.following, r.total_wait, r.makespan), (1, 1, 2, 12))

    def test_b2_and_c_report_unresolved_blocking(self) -> None:
        for scenario in (scenario_four_way_intersection(), scenario_head_on()):
            for policy in (FIXED, RR):
                with self.subTest(scenario.name, policy=policy):
                    r = run_scenario(scenario, policy)
                    self.assertEqual(r.outcome, "STUCK")
                    self.assertIsNone(r.makespan)
                    self.assertGreaterEqual(r.edge, 1)
                    self.assertGreaterEqual(r.circular_ticks, 1)
                    self.assertLess(r.ticks, 50)  # stopped at the fixed point

    def test_d1_bottleneck_completes_with_queueing(self) -> None:
        r = run_scenario(scenario_one_way_bottleneck(), FIXED)
        self.assertEqual(r.outcome, "COMPLETED")
        self.assertEqual(r.edge, 0)  # one-way traffic: no swaps
        self.assertGreater(r.total_wait, 0)
        self.assertGreater(r.following, 0)

    def test_e_dynamic_obstacle_invalidates_and_recovers(self) -> None:
        scenario = scenario_dynamic_obstacle()
        r = run_scenario(scenario, FIXED)
        self.assertEqual(r.invalidations, 4)
        self.assertEqual(r.plans, 8)  # initial + one replan each
        self.assertEqual(r.outcome, "COMPLETED")
        wall = set(scenario.events[0].cells)
        for tick_moves in r.trace:
            for _, target in tick_moves:
                self.assertNotIn(target, wall)
        # The tick in which the wall appeared commits no move.
        self.assertEqual(r.trace[4], ())

    def test_no_violations_anywhere(self) -> None:
        scenarios = standard_scenarios() + [scenario_random(n, 40, seed=1) for n in (5, 25, 50)]
        for s in scenarios:
            for policy in (FIXED, RR):
                with self.subTest(s.name, policy=policy):
                    self.assertEqual(run_scenario(s, policy).violations, 0)

    def test_tick_limit_reported_as_incomplete(self) -> None:
        r = run_scenario(scenario_independent(), FIXED, max_ticks=5)
        self.assertEqual((r.outcome, r.ticks, r.makespan), ("TICK_LIMIT", 5, None))
        self.assertEqual(r.arrived, 0)

    def test_policies_compared_on_identical_scenario(self) -> None:
        s = scenario_congested()
        a, b = run_scenario(s, FIXED), run_scenario(s, RR)
        self.assertEqual((a.agents, a.scenario), (b.agents, b.scenario))
        self.assertNotEqual(a.policy, b.policy)


class TestRunnerAndReporting(unittest.TestCase):
    def test_run_repeated_is_deterministic(self) -> None:
        r = run_repeated(scenario_one_way_bottleneck(9), RR, repeats=3)
        self.assertEqual(r.outcome, "COMPLETED")
        with self.assertRaises(ValueError):
            run_repeated(scenario_intersection(), FIXED, repeats=0)

    def test_metric_definitions(self) -> None:
        r = run_scenario(scenario_one_way_bottleneck(5), FIXED)
        self.assertAlmostEqual(r.completion_rate, r.arrived / r.agents)
        self.assertAlmostEqual(r.avg_moves, r.total_moves / r.agents)
        self.assertAlmostEqual(r.avg_wait, r.total_wait / r.agents)
        # Every rejected proposal is exactly one waiting tick for one agent.
        self.assertEqual(r.total_wait, r.rejected)
        # vertex counts contested cells, so rejections >= the sum of the per-kind counters
        # except edge (pairs: two rejections each).
        self.assertGreaterEqual(r.rejected, r.vertex + 2 * r.edge + r.occupied + r.following)
        self.assertGreaterEqual(r.p95_tick_ms, r.median_tick_ms)

    def test_percentile_nearest_rank(self) -> None:
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 50), 50)
        self.assertEqual(percentile([3.0], 95), 3.0)
        self.assertEqual(percentile([], 95), 0.0)

    def test_formatting_includes_every_run(self) -> None:
        rows = [run_scenario(scenario_random(n, 30, seed=s), FIXED) for n in (1, 5) for s in (1, 2)]
        table = format_scaling(rows, "30x30")
        self.assertIn("| 1 | 2 |", table)
        self.assertIn("| 5 | 2 |", table)
        self.assertEqual(format_results(rows).count("\n"), len(rows) + 1)
        self.assertIsInstance(rows[0], MultiAgentResult)


if __name__ == "__main__":
    unittest.main()
