"""Tests for the Agent: initialisation, movement rules, state machine, invalidation."""

import unittest

from gridworld.agent import Agent, AgentError, AgentState
from gridworld.environment import Direction, GridEnvironment
from gridworld.pathfinding import ALGORITHMS, CostMap, is_valid_path


def run_to_end(agent: Agent, limit: int = 10_000) -> int:
    moves = 0
    while agent.step():
        moves += 1
        if moves > limit:
            raise AssertionError("agent did not terminate")
    return moves


class TestInitialisation(unittest.TestCase):
    def test_defaults(self) -> None:
        env = GridEnvironment(5, 5)
        agent = Agent("agent-1", env, (1, 2))
        self.assertEqual(agent.agent_id, "agent-1")
        self.assertEqual(agent.position, (1, 2))
        self.assertEqual(agent.start, (1, 2))
        self.assertIsNone(agent.goal)
        self.assertEqual(agent.state, AgentState.IDLE)
        self.assertEqual(agent.path, ())
        self.assertFalse(agent.has_plan)

    def test_invalid_start_or_goal(self) -> None:
        env = GridEnvironment(5, 5)
        env.add_obstacle((2, 2))
        for bad in [(5, 0), (0, -1), (2, 2)]:
            with self.subTest(bad=bad):
                with self.assertRaises(AgentError):
                    Agent("a", env, bad)
                with self.assertRaises(AgentError):
                    Agent("a", env, (0, 0), goal=bad)

    def test_independent_identities(self) -> None:
        env = GridEnvironment(5, 5)
        a, b = Agent("a", env, (0, 0), (4, 4)), Agent("b", env, (4, 0), (0, 4))
        a.plan()
        a.step()
        self.assertEqual(b.position, (4, 0))
        self.assertEqual(b.state, AgentState.IDLE)


class TestManualMovement(unittest.TestCase):
    def setUp(self) -> None:
        self.env = GridEnvironment(3, 3)
        self.env.add_obstacle((1, 1))
        self.agent = Agent("a", self.env, (0, 0))

    def test_valid_moves(self) -> None:
        self.agent.move(Direction.RIGHT)
        self.assertEqual(self.agent.position, (0, 1))
        self.agent.move(Direction.LEFT)
        self.agent.move(Direction.DOWN)
        self.assertEqual(self.agent.position, (1, 0))
        self.assertEqual(self.agent.steps_taken, 3)

    def test_cannot_leave_environment(self) -> None:
        for direction in (Direction.UP, Direction.LEFT):
            with self.subTest(direction=direction):
                with self.assertRaises(AgentError):
                    self.agent.move(direction)
                self.assertEqual(self.agent.position, (0, 0))

    def test_cannot_enter_obstacle(self) -> None:
        self.agent.move(Direction.RIGHT)
        with self.assertRaises(AgentError):
            self.agent.move(Direction.DOWN)  # (1,1) is an obstacle
        self.assertEqual(self.agent.position, (0, 1))
        self.assertEqual(self.agent.steps_taken, 1)

    def test_manual_move_to_goal_arrives(self) -> None:
        self.agent.set_goal((0, 1))
        self.agent.move(Direction.RIGHT)
        self.assertEqual(self.agent.state, AgentState.ARRIVED)


class TestPlanningAndExecution(unittest.TestCase):
    def test_full_lifecycle(self) -> None:
        env = GridEnvironment(5, 5)
        env.add_obstacle((1, 1))
        agent = Agent("a", env, (0, 0), (4, 4))
        result = agent.plan("A*")
        self.assertEqual(agent.state, AgentState.READY)
        self.assertTrue(is_valid_path(env, agent.path, (0, 0), (4, 4)))
        self.assertEqual(agent.path, result.path)
        self.assertEqual(len(agent.remaining_path), 8)

        self.assertTrue(agent.step())
        self.assertEqual(agent.state, AgentState.MOVING)
        self.assertEqual(agent.position, result.path[1])
        self.assertEqual(len(agent.remaining_path), 7)

        moves = 1 + run_to_end(agent)
        self.assertEqual(moves, result.path_length)
        self.assertEqual(agent.position, (4, 4))
        self.assertEqual(agent.state, AgentState.ARRIVED)
        self.assertEqual(agent.remaining_path, ())
        self.assertFalse(agent.step())  # nothing left to do

    def test_every_algorithm_reaches_goal(self) -> None:
        env = GridEnvironment(10, 10)
        env.generate_random_obstacles(0.2, seed=4)
        env.remove_obstacle((0, 0))
        env.remove_obstacle((9, 9))
        for name in ALGORITHMS:
            with self.subTest(name):
                agent = Agent("a", env, (0, 0), (9, 9))
                result = agent.plan(name)
                self.assertTrue(result.found)
                visited = [agent.position]
                while agent.step():
                    visited.append(agent.position)
                    self.assertTrue(env.is_free(agent.position))  # never on an obstacle
                self.assertEqual(tuple(visited), result.path)
                self.assertEqual(agent.state, AgentState.ARRIVED)

    def test_plan_requires_goal_and_known_algorithm(self) -> None:
        agent = Agent("a", GridEnvironment(4, 4), (0, 0))
        with self.assertRaises(AgentError):
            agent.plan()
        agent.set_goal((3, 3))
        with self.assertRaises(AgentError):
            agent.plan("DFS")

    def test_unreachable(self) -> None:
        env = GridEnvironment(3, 3)
        env.add_obstacle((1, 2))
        env.add_obstacle((2, 1))
        agent = Agent("a", env, (0, 0), (2, 2))
        result = agent.plan("BFS")
        self.assertFalse(result.found)
        self.assertEqual(agent.state, AgentState.UNREACHABLE)
        self.assertFalse(agent.step())
        self.assertEqual(agent.position, (0, 0))

    def test_already_at_goal(self) -> None:
        env = GridEnvironment(3, 3)
        agent = Agent("a", env, (0, 0), (0, 1))
        agent.move(Direction.RIGHT)
        agent.plan()
        self.assertEqual(agent.state, AgentState.ARRIVED)

    def test_weighted_plan(self) -> None:
        env = GridEnvironment(3, 3)
        agent = Agent("a", env, (1, 0), (1, 2))
        result = agent.plan("Dijkstra", CostMap({(1, 1): 10.0}))
        self.assertNotIn((1, 1), result.path)
        self.assertEqual(result.path_cost, 4.0)

    def test_set_goal_clears_plan(self) -> None:
        agent = Agent("a", GridEnvironment(4, 4), (0, 0), (3, 3))
        agent.plan()
        agent.set_goal((0, 3))
        self.assertEqual(agent.state, AgentState.IDLE)
        self.assertEqual(agent.path, ())

    def test_reset(self) -> None:
        env = GridEnvironment(4, 4)
        agent = Agent("a", env, (0, 0), (3, 3))
        agent.plan()
        agent.step()
        agent.step()
        agent.reset()
        self.assertEqual(agent.position, (0, 0))
        self.assertEqual(agent.state, AgentState.IDLE)
        self.assertEqual(agent.steps_taken, 0)
        self.assertEqual(agent.goal, (3, 3))  # destination is kept
        agent.plan()
        self.assertEqual(agent.state, AgentState.READY)


class TestPathInvalidation(unittest.TestCase):
    def setUp(self) -> None:
        self.env = GridEnvironment(5, 5)
        self.agent = Agent("a", self.env, (0, 0), (0, 4))
        self.agent.plan("BFS")  # straight along row 0

    def test_obstacle_on_path_stops_agent(self) -> None:
        self.agent.step()
        self.assertTrue(self.agent.is_plan_valid())
        self.env.add_obstacle((0, 3))  # directly ahead
        self.assertFalse(self.agent.is_plan_valid())
        self.assertFalse(self.agent.step())
        self.assertEqual(self.agent.position, (0, 1))  # did not move
        self.assertEqual(self.agent.state, AgentState.IDLE)
        self.assertEqual(self.agent.path, ())

    def test_any_change_invalidates(self) -> None:
        # Conservative policy: any environment change invalidates the plan.
        self.env.add_obstacle((4, 4))
        self.assertFalse(self.agent.step())
        self.assertEqual(self.agent.state, AgentState.IDLE)

    def test_noop_edit_keeps_plan(self) -> None:
        self.env.remove_obstacle((3, 3))  # already free: not a change
        self.assertTrue(self.agent.is_plan_valid())

    def test_replan_from_current_position(self) -> None:
        self.agent.step()
        self.env.add_obstacle((0, 2))
        self.agent.step()  # invalidated
        result = self.agent.plan("A*")
        self.assertEqual(result.start, (0, 1))
        self.assertNotIn((0, 2), result.path)
        run_to_end(self.agent)
        self.assertEqual(self.agent.position, (0, 4))
        self.assertEqual(self.agent.state, AgentState.ARRIVED)


class TestV3Extensions(unittest.TestCase):
    """next_move, waiting statistics, per-agent algorithm and adopt_plan (V3)."""

    def test_next_move_is_read_only(self) -> None:
        env = GridEnvironment(4, 4)
        agent = Agent("a", env, (0, 0), (0, 3))
        self.assertIsNone(agent.next_move())  # no plan yet
        agent.plan()
        before = (agent.position, agent.state, agent.path, agent.steps_taken)
        self.assertEqual(agent.next_move(), (0, 1))
        self.assertEqual(agent.next_move(), (0, 1))
        self.assertEqual(before, (agent.position, agent.state, agent.path, agent.steps_taken))
        agent.step()
        self.assertEqual(agent.next_move(), (0, 2))

    def test_next_move_none_when_plan_stale_or_finished(self) -> None:
        env = GridEnvironment(4, 4)
        agent = Agent("a", env, (0, 0), (0, 1))
        agent.plan()
        env.add_obstacle((3, 3))
        self.assertIsNone(agent.next_move())
        self.assertEqual(agent.state, AgentState.READY)  # next_move does not invalidate
        agent.plan()
        agent.step()
        self.assertIsNone(agent.next_move())  # arrived

    def test_waiting_statistics(self) -> None:
        agent = Agent("a", GridEnvironment(3, 3), (0, 0), (0, 2))
        agent.plan()
        agent.record_wait("blocked by b")
        agent.record_wait("blocked by b")
        self.assertEqual((agent.waiting_ticks, agent.consecutive_waits), (2, 2))
        self.assertTrue(agent.is_waiting)
        self.assertEqual(agent.last_blocked_reason, "blocked by b")
        agent.step()
        self.assertEqual((agent.waiting_ticks, agent.consecutive_waits), (2, 0))
        self.assertFalse(agent.is_waiting)
        agent.reset()
        self.assertEqual((agent.waiting_ticks, agent.consecutive_waits), (0, 0))
        self.assertIsNone(agent.last_blocked_reason)

    def test_per_agent_algorithm(self) -> None:
        env = GridEnvironment(4, 4)
        self.assertEqual(Agent("a", env, (0, 0), (3, 3)).plan().algorithm, "A*")  # V2 default
        agent = Agent("b", env, (0, 0), (3, 3), algorithm="BFS")
        self.assertEqual(agent.plan().algorithm, "BFS")
        self.assertEqual(agent.plan("Dijkstra").algorithm, "Dijkstra")  # explicit wins
        with self.assertRaises(AgentError):
            Agent("c", env, (0, 0), algorithm="DFS")

    def test_adopt_plan_accepts_fresh_rejects_stale(self) -> None:
        from gridworld.pathfinding import bfs
        env = GridEnvironment(4, 4)
        agent = Agent("a", env, (0, 0), (3, 3))
        fresh = bfs(env, (0, 0), (3, 3))
        self.assertTrue(agent.adopt_plan(fresh, env.version))
        self.assertEqual(agent.state, AgentState.READY)
        self.assertEqual(agent.path, fresh.path)

        version = env.version
        env.add_obstacle((2, 2))
        agent.invalidate_plan()
        self.assertFalse(agent.adopt_plan(fresh, version))  # computed for old environment
        self.assertEqual(agent.state, AgentState.IDLE)
        other_start = bfs(env, (0, 1), (3, 3))
        self.assertFalse(agent.adopt_plan(other_start, env.version))  # wrong start
        other_goal = bfs(env, (0, 0), (3, 2))
        self.assertFalse(agent.adopt_plan(other_goal, env.version))  # wrong goal
        self.assertEqual(agent.path, ())


if __name__ == "__main__":
    unittest.main()
