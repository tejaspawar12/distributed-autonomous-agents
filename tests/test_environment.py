"""Unit tests for the pure environment logic (no Pygame required)."""

import unittest

from gridworld.environment import (
    Cell,
    Direction,
    GridEnvironment,
    InvalidOperationError,
    InvalidPositionError,
)


class TestConstruction(unittest.TestCase):
    def test_new_grid_is_empty(self) -> None:
        env = GridEnvironment(3, 4)
        self.assertEqual((env.rows, env.cols), (3, 4))
        self.assertEqual(env.to_matrix(), [[0] * 4 for _ in range(3)])
        self.assertIsNone(env.start)
        self.assertIsNone(env.goal)

    def test_invalid_dimensions_rejected(self) -> None:
        for rows, cols in [(1, 5), (5, 0), (-3, 5), (101, 5), (5, 2.5), (True, 5)]:
            with self.subTest(rows=rows, cols=cols):
                with self.assertRaises(InvalidOperationError):
                    GridEnvironment(rows, cols)


class TestBounds(unittest.TestCase):
    def setUp(self) -> None:
        self.env = GridEnvironment(3, 5)

    def test_in_bounds(self) -> None:
        self.assertTrue(self.env.in_bounds((0, 0)))
        self.assertTrue(self.env.in_bounds((2, 4)))
        for pos in [(3, 0), (0, 5), (-1, 0), (0, -1)]:
            self.assertFalse(self.env.in_bounds(pos))

    def test_malformed_positions(self) -> None:
        for pos in [(1,), (1, 2, 3), [1, 2], (1.0, 2), ("a", 0), (True, 0), None]:
            with self.subTest(pos=pos):
                self.assertFalse(self.env.in_bounds(pos))  # type: ignore[arg-type]
                with self.assertRaises(InvalidPositionError):
                    self.env.add_obstacle(pos)  # type: ignore[arg-type]

    def test_out_of_bounds_operations_raise(self) -> None:
        with self.assertRaises(InvalidPositionError):
            self.env.add_obstacle((3, 0))
        with self.assertRaises(InvalidPositionError):
            self.env.set_start((0, 5))
        with self.assertRaises(InvalidPositionError):
            self.env.get_cell((-1, 0))


class TestObstacles(unittest.TestCase):
    def setUp(self) -> None:
        self.env = GridEnvironment(4, 4)

    def test_add_and_remove(self) -> None:
        self.env.add_obstacle((1, 2))
        self.assertTrue(self.env.is_obstacle((1, 2)))
        self.assertEqual(self.env.get_cell((1, 2)), Cell.OBSTACLE)
        self.env.remove_obstacle((1, 2))
        self.assertTrue(self.env.is_free((1, 2)))

    def test_toggle(self) -> None:
        self.assertTrue(self.env.toggle_obstacle((0, 0)))
        self.assertFalse(self.env.toggle_obstacle((0, 0)))
        self.assertTrue(self.env.is_free((0, 0)))

    def test_cannot_place_obstacle_on_start_or_goal(self) -> None:
        self.env.set_start((0, 0))
        self.env.set_goal((3, 3))
        with self.assertRaises(InvalidOperationError):
            self.env.add_obstacle((0, 0))
        with self.assertRaises(InvalidOperationError):
            self.env.toggle_obstacle((3, 3))
        self.assertTrue(self.env.is_free((0, 0)))

    def test_obstacles_set_and_matrix(self) -> None:
        self.env.add_obstacle((0, 1))
        self.env.add_obstacle((2, 3))
        self.assertEqual(self.env.obstacles(), {(0, 1), (2, 3)})
        self.assertEqual(self.env.to_matrix()[0], [0, 1, 0, 0])

    def test_to_matrix_is_a_copy(self) -> None:
        matrix = self.env.to_matrix()
        matrix[0][0] = 1
        self.assertTrue(self.env.is_free((0, 0)))


class TestStartGoal(unittest.TestCase):
    def setUp(self) -> None:
        self.env = GridEnvironment(5, 5)

    def test_set_and_clear(self) -> None:
        self.env.set_start((1, 1))
        self.env.set_goal((4, 4))
        self.assertEqual((self.env.start, self.env.goal), ((1, 1), (4, 4)))
        self.env.clear_start()
        self.env.clear_goal()
        self.assertIsNone(self.env.start)
        self.assertIsNone(self.env.goal)

    def test_start_and_goal_cannot_overlap(self) -> None:
        self.env.set_start((2, 2))
        with self.assertRaises(InvalidOperationError):
            self.env.set_goal((2, 2))
        self.env.set_goal((3, 3))
        with self.assertRaises(InvalidOperationError):
            self.env.set_start((3, 3))
        self.assertEqual(self.env.start, (2, 2))  # unchanged after failure

    def test_cannot_place_on_obstacle(self) -> None:
        self.env.add_obstacle((1, 1))
        with self.assertRaises(InvalidOperationError):
            self.env.set_start((1, 1))
        with self.assertRaises(InvalidOperationError):
            self.env.set_goal((1, 1))

    def test_moving_start(self) -> None:
        self.env.set_start((0, 0))
        self.env.set_start((0, 1))
        self.assertEqual(self.env.start, (0, 1))


class TestRandomAndReset(unittest.TestCase):
    def setUp(self) -> None:
        self.env = GridEnvironment(10, 10)

    def test_random_respects_density_and_endpoints(self) -> None:
        self.env.set_start((0, 0))
        self.env.set_goal((9, 9))
        placed = self.env.generate_random_obstacles(0.5, seed=1)
        self.assertEqual(placed, round(98 * 0.5))
        self.assertEqual(self.env.stats().obstacle_count, placed)
        self.assertTrue(self.env.is_free((0, 0)))
        self.assertTrue(self.env.is_free((9, 9)))

    def test_random_full_density_never_covers_endpoints(self) -> None:
        self.env.set_start((5, 5))
        self.env.generate_random_obstacles(1.0)
        self.assertEqual(self.env.stats().obstacle_count, 99)
        self.assertTrue(self.env.is_free((5, 5)))

    def test_random_is_reproducible_with_seed(self) -> None:
        self.env.generate_random_obstacles(0.3, seed=42)
        first = self.env.obstacles()
        self.env.generate_random_obstacles(0.3, seed=42)
        self.assertEqual(first, self.env.obstacles())

    def test_random_replaces_existing_obstacles(self) -> None:
        self.env.generate_random_obstacles(0.0)
        self.assertEqual(self.env.obstacles(), set())

    def test_invalid_density(self) -> None:
        for density in (-0.1, 1.1):
            with self.assertRaises(InvalidOperationError):
                self.env.generate_random_obstacles(density)

    def test_reset(self) -> None:
        self.env.add_obstacle((3, 3))
        self.env.set_start((0, 0))
        self.env.set_goal((1, 1))
        self.env.reset()
        self.assertEqual(self.env.obstacles(), set())
        self.assertIsNone(self.env.start)
        self.assertIsNone(self.env.goal)
        self.assertEqual((self.env.rows, self.env.cols), (10, 10))


class TestResize(unittest.TestCase):
    def test_grow_preserves_content(self) -> None:
        env = GridEnvironment(3, 3)
        env.add_obstacle((1, 1))
        env.set_start((2, 2))
        env.resize(5, 6)
        self.assertEqual((env.rows, env.cols), (5, 6))
        self.assertTrue(env.is_obstacle((1, 1)))
        self.assertEqual(env.start, (2, 2))
        self.assertTrue(env.is_free((4, 5)))

    def test_shrink_drops_out_of_bounds(self) -> None:
        env = GridEnvironment(5, 5)
        env.add_obstacle((4, 4))
        env.add_obstacle((0, 1))
        env.set_start((0, 0))
        env.set_goal((4, 0))
        env.resize(3, 3)
        self.assertEqual(env.obstacles(), {(0, 1)})
        self.assertEqual(env.start, (0, 0))
        self.assertIsNone(env.goal)

    def test_invalid_resize_leaves_env_unchanged(self) -> None:
        env = GridEnvironment(4, 4)
        with self.assertRaises(InvalidOperationError):
            env.resize(1, 4)
        self.assertEqual((env.rows, env.cols), (4, 4))


class TestStats(unittest.TestCase):
    def test_stats(self) -> None:
        env = GridEnvironment(4, 5)
        env.add_obstacle((0, 0))
        env.add_obstacle((1, 1))
        env.set_start((3, 4))
        s = env.stats()
        self.assertEqual(s.total_cells, 20)
        self.assertEqual(s.obstacle_count, 2)
        self.assertEqual(s.free_count, 18)
        self.assertAlmostEqual(s.obstacle_density, 0.1)
        self.assertEqual(s.start, (3, 4))
        self.assertIsNone(s.goal)


class TestV2Additions(unittest.TestCase):
    """version counter and neighbors() added in V2 for agents and pathfinding."""

    def test_version_changes_on_every_mutation(self) -> None:
        env = GridEnvironment(5, 5)
        mutations = [
            lambda: env.add_obstacle((1, 1)),
            lambda: env.remove_obstacle((1, 1)),
            lambda: env.set_start((0, 0)),
            lambda: env.set_goal((4, 4)),
            lambda: env.clear_start(),
            lambda: env.clear_goal(),
            lambda: env.generate_random_obstacles(0.2, seed=1),
            lambda: env.clear_obstacles(),
            lambda: env.resize(6, 6),
            lambda: env.reset(),
        ]
        for i, mutate in enumerate(mutations):
            before = env.version
            mutate()
            self.assertGreater(env.version, before, f"mutation {i} did not bump version")

    def test_version_unchanged_by_noops_and_reads(self) -> None:
        env = GridEnvironment(5, 5)
        env.add_obstacle((2, 2))
        before = env.version
        env.add_obstacle((2, 2))  # already an obstacle
        env.remove_obstacle((3, 3))  # already free
        env.stats()
        env.neighbors((0, 0))
        env.to_matrix()
        self.assertEqual(env.version, before)

    def test_neighbors(self) -> None:
        env = GridEnvironment(3, 3)
        env.add_obstacle((0, 1))
        self.assertEqual(env.neighbors((0, 0)), [(1, 0)])  # up/left out of bounds, right blocked
        self.assertEqual(env.neighbors((1, 1)), [(2, 1), (1, 0), (1, 2)])  # Direction order
        self.assertEqual(Direction.UP.apply((1, 1)), (0, 1))


    def test_random_obstacles_respect_reserved_cells(self) -> None:
        env = GridEnvironment(6, 6)
        reserved = {(0, 0), (2, 3), (5, 5)}
        placed = env.generate_random_obstacles(1.0, seed=4, reserved=reserved)
        self.assertEqual(placed, 36 - 3)
        self.assertFalse(reserved & env.obstacles())

    def test_random_obstacles_unchanged_without_reserved(self) -> None:
        # The V3 parameter must not change V1/V2 seeded layouts.
        a, b = GridEnvironment(10, 10), GridEnvironment(10, 10)
        a.generate_random_obstacles(0.3, seed=9)
        b.generate_random_obstacles(0.3, seed=9, reserved=())
        self.assertEqual(a.obstacles(), b.obstacles())


if __name__ == "__main__":
    unittest.main()
