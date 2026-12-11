"""Tests for benchmark scenarios and the evaluation harness."""

import math
import unittest

from gridworld.evaluation import (
    BenchmarkRow,
    compare_algorithms,
    consistency_problems,
    default_scenarios,
    empty_scenario,
    format_table,
    narrow_passages_scenario,
    random_scenario,
    run_scenario,
    unreachable_scenario,
    weighted_terrain_scenario,
)
from gridworld.pathfinding import astar, bfs, dijkstra, manhattan


class TestScenarios(unittest.TestCase):
    def test_generation_is_deterministic(self) -> None:
        first, second = default_scenarios(), default_scenarios()
        self.assertEqual([s.name for s in first], [s.name for s in second])
        for a, b in zip(first, second):
            self.assertEqual(a.obstacles, b.obstacles)
            self.assertEqual((a.start, a.goal), (b.start, b.goal))
            self.assertEqual(dict(a.costs.weights), dict(b.costs.weights))

    def test_scenarios_build_valid_environments(self) -> None:
        for s in default_scenarios():
            with self.subTest(s.name):
                env = s.build()
                self.assertEqual(env.obstacles(), set(s.obstacles))
                self.assertEqual((env.start, env.goal), (s.start, s.goal))

    def test_random_scenario_is_solvable_and_dense(self) -> None:
        s = random_scenario(30, 0.35, seed=1, label="dense")
        env = s.build()
        self.assertTrue(bfs(env, s.start, s.goal).found)
        self.assertAlmostEqual(len(s.obstacles) / (30 * 30 - 2), 0.35, places=2)

    def test_unreachable_scenario(self) -> None:
        s = unreachable_scenario(30)
        r = bfs(s.build(), s.start, s.goal)
        self.assertFalse(r.found)
        self.assertGreater(r.nodes_explored, 100)  # start is not trivially boxed in

    def test_narrow_passages_force_long_route(self) -> None:
        s = narrow_passages_scenario(20)
        r = bfs(s.build(), s.start, s.goal)
        self.assertTrue(r.found)
        self.assertGreater(r.path_length, 2 * manhattan(s.start, s.goal))

    def test_weighted_terrain_separates_distance_from_cost(self) -> None:
        s = weighted_terrain_scenario(20)
        env = s.build()
        b = bfs(env, s.start, s.goal, s.costs)
        d = dijkstra(env, s.start, s.goal, s.costs)
        a = astar(env, s.start, s.goal, s.costs)
        self.assertLess(b.path_length, d.path_length)  # BFS: fewest moves
        self.assertLess(d.path_cost, b.path_cost)  # Dijkstra: lowest cost
        self.assertEqual(d.path_cost, a.path_cost)  # A*: also lowest cost


class TestHarness(unittest.TestCase):
    def test_run_scenario_rows(self) -> None:
        rows = run_scenario(empty_scenario(10), repeats=3)
        self.assertEqual([r.algorithm for r in rows], ["BFS", "Dijkstra", "A*"])
        for r in rows:
            self.assertTrue(r.found)
            self.assertEqual(r.path_length, 18)
            self.assertEqual(r.repeats, 3)
            self.assertGreaterEqual(r.median_ms, 0.0)
        self.assertEqual(consistency_problems(rows), [])

    def test_default_suite_is_consistent(self) -> None:
        rows = []
        for s in default_scenarios():
            rows.extend(run_scenario(s, repeats=1))
        self.assertEqual(consistency_problems(rows), [])

    def test_consistency_detects_disagreement(self) -> None:
        def row(algo, found, length, cost):
            return BenchmarkRow("x", algo, found, length, cost, 1, 0.1, 1, True)

        rows = [row("BFS", True, 5, 5.0), row("Dijkstra", True, 5, 5.0), row("A*", True, 6, 6.0)]
        self.assertEqual(len(consistency_problems(rows)), 1)
        rows = [row("BFS", True, 5, 5.0), row("Dijkstra", False, None, math.inf),
                row("A*", True, 5, 5.0)]
        self.assertIn("reachability", consistency_problems(rows)[0])

    def test_compare_algorithms_validates_repeats(self) -> None:
        s = empty_scenario(5)
        with self.assertRaises(ValueError):
            compare_algorithms(s.build(), s.start, s.goal, repeats=0)

    def test_format_table(self) -> None:
        s = unreachable_scenario(20)
        table = format_table(run_scenario(s, repeats=1))
        self.assertIn("| Scenario |", table)
        self.assertEqual(table.count("\n"), 4)  # header, separator, 3 rows
        self.assertIn("| no | — | — |", table)


if __name__ == "__main__":
    unittest.main()
