"""Tests for BFS, Dijkstra and A*: validity, optimality and edge cases.

Optimality is checked against (a) hand-computed answers on small grids and
(b) an independent brute-force oracle that enumerates every simple path.
"""

import math
import random
import unittest

from gridworld.environment import GridEnvironment, InvalidPositionError, Position
from gridworld.pathfinding import (
    ALGORITHMS,
    CostMap,
    astar,
    bfs,
    dijkstra,
    is_valid_path,
    manhattan,
    path_cost,
    reconstruct_path,
)


def make_env(rows: int, cols: int, obstacles=()) -> GridEnvironment:
    env = GridEnvironment(rows, cols)
    for cell in obstacles:
        env.add_obstacle(cell)
    return env


def brute_force_min_cost(
    env: GridEnvironment, start: Position, goal: Position, costs: CostMap
) -> float:
    """Independent oracle: DFS over every simple path; returns the minimum cost.

    Shares no code with the algorithms under test (no neighbors(), no heaps).
    Exponential, so only for tiny grids.
    """
    best = math.inf

    def dfs(cell: Position, visited: set, cost: float) -> None:
        nonlocal best
        if cost >= best:
            return
        if cell == goal:
            best = cost
            return
        r, c = cell
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            nxt = (nr, nc)
            if 0 <= nr < env.rows and 0 <= nc < env.cols and nxt not in visited \
                    and not env.is_obstacle(nxt):
                visited.add(nxt)
                dfs(nxt, visited, cost + costs.cost(nxt))
                visited.remove(nxt)

    if env.is_obstacle(start) or env.is_obstacle(goal):
        return math.inf
    dfs(start, {start}, 0.0)
    return best


class TestHelpers(unittest.TestCase):
    def test_manhattan(self) -> None:
        self.assertEqual(manhattan((0, 0), (3, 4)), 7)
        self.assertEqual(manhattan((5, 2), (1, 6)), 8)

    def test_reconstruct_path(self) -> None:
        came_from = {(0, 0): None, (0, 1): (0, 0), (1, 1): (0, 1), (2, 1): (1, 1)}
        self.assertEqual(reconstruct_path(came_from, (2, 1)), [(0, 0), (0, 1), (1, 1), (2, 1)])
        self.assertEqual(reconstruct_path(came_from, (0, 0)), [(0, 0)])

    def test_is_valid_path(self) -> None:
        env = make_env(3, 3, [(1, 1)])
        self.assertTrue(is_valid_path(env, [(0, 0), (0, 1), (0, 2)], (0, 0), (0, 2)))
        self.assertFalse(is_valid_path(env, [(0, 0), (1, 1), (1, 2)], (0, 0), (1, 2)))  # obstacle
        self.assertFalse(is_valid_path(env, [(0, 0), (1, 1)], (0, 0), (1, 1)))  # diagonal
        self.assertFalse(is_valid_path(env, [(0, 0), (0, 2)], (0, 0), (0, 2)))  # jump
        self.assertFalse(is_valid_path(env, [], (0, 0), (0, 0)))

    def test_cost_map(self) -> None:
        costs = CostMap({(0, 1): 5.0, (1, 1): 0.5})
        self.assertEqual(costs.cost((0, 1)), 5.0)
        self.assertEqual(costs.cost((2, 2)), 1.0)
        self.assertEqual(costs.min_cost, 0.5)
        self.assertEqual(path_cost([(0, 0), (0, 1), (1, 1)], costs), 5.5)
        self.assertEqual(path_cost([], costs), math.inf)
        with self.assertRaises(ValueError):
            CostMap({(0, 0): -1.0})
        with self.assertRaises(ValueError):
            CostMap(default=-0.1)


class TestKnownAnswers(unittest.TestCase):
    """Small grids whose optimal answer is known by hand."""

    def test_empty_grid_is_manhattan(self) -> None:
        env = make_env(5, 7)
        for name, search in ALGORITHMS.items():
            with self.subTest(name):
                r = search(env, (0, 0), (4, 6))
                self.assertTrue(is_valid_path(env, r.path, (0, 0), (4, 6)))
                self.assertEqual(r.path_length, 10)
                self.assertEqual(r.path_cost, 10.0)

    def test_wall_with_gap_forces_detour(self) -> None:
        # 5x5, wall down column 2 except row 4:
        #   S . # . G
        #   . . # . .
        #   . . # . .
        #   . . # . .
        #   . . . . .
        # Shortest: down 4, right 4, up 4 = 12 moves.
        env = make_env(5, 5, [(r, 2) for r in range(4)])
        for name, search in ALGORITHMS.items():
            with self.subTest(name):
                r = search(env, (0, 0), (0, 4))
                self.assertTrue(is_valid_path(env, r.path, (0, 0), (0, 4)))
                self.assertEqual(r.path_length, 12)
                self.assertIn((4, 2), r.path)  # must use the only gap

    def test_weighted_detour(self) -> None:
        # 3x3, centre costs 10. Straight through (1,1) from (1,0) to (1,2): 10 + 1 = 11.
        # Around via top row: (0,0),(0,1),(0,2),(1,2) = 4 moves, cost 4.
        env = make_env(3, 3)
        costs = CostMap({(1, 1): 10.0})
        b = bfs(env, (1, 0), (1, 2), costs)
        self.assertEqual((b.path_length, b.path_cost), (2, 11.0))  # fewest moves
        for search in (dijkstra, astar):
            with self.subTest(search.__name__):
                r = search(env, (1, 0), (1, 2), costs)
                self.assertTrue(is_valid_path(env, r.path, (1, 0), (1, 2)))
                self.assertEqual((r.path_length, r.path_cost), (4, 4.0))
                self.assertNotIn((1, 1), r.path)

    def test_astar_heuristic_scaled_for_cheap_cells(self) -> None:
        # Direct route along row 0 costs 1 per move (4 total). Rows 1-2 cost
        # 0.1: down (0.1), along row 1 (4 x 0.1), back up into the goal (1.0)
        # = 6 moves costing 1.5. An unscaled Manhattan heuristic overestimates
        # here and makes A* return the 4.0 route; scaling by min_cost keeps it
        # optimal. (Verified against the brute-force oracle below.)
        env = make_env(3, 5)
        costs = CostMap({(r, c): 0.1 for r in (1, 2) for c in range(5)})
        for search in (dijkstra, astar):
            with self.subTest(search.__name__):
                r = search(env, (0, 0), (0, 4), costs)
                self.assertAlmostEqual(r.path_cost, 1.5)
                self.assertEqual(r.path_length, 6)
        self.assertAlmostEqual(brute_force_min_cost(env, (0, 0), (0, 4), costs), 1.5)


class TestEdgeCases(unittest.TestCase):
    def test_unreachable(self) -> None:
        # Goal (2,2) sealed off by obstacles at (1,2) and (2,1).
        env = make_env(3, 3, [(1, 2), (2, 1)])
        for name, search in ALGORITHMS.items():
            with self.subTest(name):
                r = search(env, (0, 0), (2, 2))
                self.assertFalse(r.found)
                self.assertEqual(r.path, ())
                self.assertIsNone(r.path_length)
                self.assertEqual(r.path_cost, math.inf)
                # It had to exhaust the reachable region: 9 - 2 obstacles - goal = 6.
                self.assertEqual(r.nodes_explored, 6)

    def test_start_equals_goal(self) -> None:
        env = make_env(4, 4)
        for name, search in ALGORITHMS.items():
            with self.subTest(name):
                r = search(env, (2, 2), (2, 2))
                self.assertTrue(r.found)
                self.assertEqual(r.path, ((2, 2),))
                self.assertEqual(r.path_length, 0)
                self.assertEqual(r.path_cost, 0.0)
                self.assertEqual(r.nodes_explored, 1)

    def test_obstacle_endpoints_not_found(self) -> None:
        env = make_env(3, 3, [(1, 1)])
        for name, search in ALGORITHMS.items():
            with self.subTest(name):
                self.assertFalse(search(env, (1, 1), (0, 0)).found)
                self.assertFalse(search(env, (0, 0), (1, 1)).found)

    def test_out_of_bounds_raises(self) -> None:
        env = make_env(3, 3)
        for name, search in ALGORITHMS.items():
            with self.subTest(name):
                with self.assertRaises(InvalidPositionError):
                    search(env, (0, 0), (3, 0))
                with self.assertRaises(InvalidPositionError):
                    search(env, (-1, 0), (0, 0))

    def test_environment_not_modified(self) -> None:
        env = make_env(6, 6, [(1, 1), (2, 3), (4, 4)])
        env.set_start((0, 0))
        env.set_goal((5, 5))
        before = (env.to_matrix(), env.version, env.start, env.goal)
        for search in ALGORITHMS.values():
            search(env, (0, 0), (5, 5), CostMap({(3, 3): 4.0}))
        self.assertEqual(before, (env.to_matrix(), env.version, env.start, env.goal))

    def test_result_metadata(self) -> None:
        env = make_env(4, 4)
        for name, search in ALGORITHMS.items():
            r = search(env, (0, 0), (3, 3))
            self.assertEqual(r.algorithm, name)
            self.assertEqual((r.start, r.goal), ((0, 0), (3, 3)))
            self.assertGreaterEqual(r.time_ms, 0.0)
            self.assertEqual(r.explored[0], (0, 0))
            self.assertEqual(r.explored[-1], (3, 3))
            self.assertEqual(len(set(r.explored)), r.nodes_explored)  # no node expanded twice

    def test_deterministic(self) -> None:
        env = GridEnvironment(15, 15)
        env.generate_random_obstacles(0.25, seed=3)
        for search in ALGORITHMS.values():
            a, b = search(env, (0, 0), (14, 14)), search(env, (0, 0), (14, 14))
            self.assertEqual((a.path, a.explored), (b.path, b.explored))


class TestOptimalityAgainstOracle(unittest.TestCase):
    """Random tiny grids, compared with exhaustive search."""

    def _random_cases(self, count: int, seed: int):
        rng = random.Random(seed)
        for _ in range(count):
            rows, cols = rng.randint(2, 4), rng.randint(2, 5)
            env = GridEnvironment(rows, cols)
            env.generate_random_obstacles(rng.choice([0.0, 0.2, 0.35]), seed=rng.randrange(10**6))
            free = [(r, c) for r in range(rows) for c in range(cols) if env.is_free((r, c))]
            if len(free) < 2:
                continue
            start, goal = rng.sample(free, 2)
            yield env, start, goal

    def test_uniform_cost_all_algorithms_optimal(self) -> None:
        for i, (env, start, goal) in enumerate(self._random_cases(150, seed=11)):
            expected = brute_force_min_cost(env, start, goal, CostMap())
            for name, search in ALGORITHMS.items():
                with self.subTest(case=i, algorithm=name):
                    r = search(env, start, goal)
                    self.assertEqual(r.found, not math.isinf(expected))
                    if r.found:
                        self.assertTrue(is_valid_path(env, r.path, start, goal))
                        self.assertEqual(r.path_cost, expected)
                        self.assertEqual(r.path_length, expected)

    def test_weighted_cost_dijkstra_and_astar_optimal(self) -> None:
        rng = random.Random(5)
        for i, (env, start, goal) in enumerate(self._random_cases(150, seed=22)):
            # Include costs below 1 to exercise A*'s heuristic scaling.
            weights = {
                (r, c): rng.choice([0.5, 1.0, 2.0, 3.0, 7.0])
                for r in range(env.rows) for c in range(env.cols)
            }
            costs = CostMap(weights)
            expected = brute_force_min_cost(env, start, goal, costs)
            for search in (dijkstra, astar):
                with self.subTest(case=i, algorithm=search.__name__):
                    r = search(env, start, goal, costs)
                    self.assertEqual(r.found, not math.isinf(expected))
                    if r.found:
                        self.assertTrue(is_valid_path(env, r.path, start, goal))
                        self.assertAlmostEqual(r.path_cost, expected)

    def test_no_node_expanded_twice_with_weights(self) -> None:
        # Weighted costs create stale heap entries; each must be skipped, not
        # re-expanded, or nodes_explored would overcount.
        rng = random.Random(8)
        env = GridEnvironment(25, 25)
        env.generate_random_obstacles(0.2, seed=8)
        env.remove_obstacle((0, 0))
        env.remove_obstacle((24, 24))
        costs = CostMap({(r, c): rng.choice([1.0, 2.0, 9.0]) for r in range(25) for c in range(25)})
        for search in (dijkstra, astar):
            with self.subTest(search.__name__):
                r = search(env, (0, 0), (24, 24), costs)
                self.assertEqual(len(set(r.explored)), len(r.explored))


class TestConsistency(unittest.TestCase):
    def test_algorithms_agree_on_larger_random_grids(self) -> None:
        for seed in range(25):
            env = GridEnvironment(20, 20)
            env.generate_random_obstacles(0.3, seed=seed)
            env.remove_obstacle((0, 0))
            env.remove_obstacle((19, 19))
            results = [s(env, (0, 0), (19, 19)) for s in ALGORITHMS.values()]
            with self.subTest(seed=seed):
                self.assertEqual(len({r.found for r in results}), 1)
                self.assertEqual(len({r.path_cost for r in results}), 1)
                for r in results:
                    if r.found:
                        self.assertTrue(is_valid_path(env, r.path, (0, 0), (19, 19)))

    def test_astar_explores_no_more_than_dijkstra(self) -> None:
        env = GridEnvironment(30, 30)
        env.generate_random_obstacles(0.2, seed=9)
        env.remove_obstacle((0, 0))
        env.remove_obstacle((29, 29))
        d = dijkstra(env, (0, 0), (29, 29))
        a = astar(env, (0, 0), (29, 29))
        self.assertLessEqual(a.nodes_explored, d.nodes_explored)
        # On an empty grid A* walks straight to the goal.
        empty = GridEnvironment(30, 30)
        self.assertEqual(astar(empty, (0, 0), (29, 29)).nodes_explored, 59)
        self.assertEqual(dijkstra(empty, (0, 0), (29, 29)).nodes_explored, 900)


if __name__ == "__main__":
    unittest.main()
