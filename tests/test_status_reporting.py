"""v4.0.1 regression tests: honest outcome reporting and rejection labels.

Defects fixed:
1. The multi-agent and networked UIs said "Completed" whenever no agent held
   a plan (``SimulationStatus.COMPLETED``), even if agents were unreachable or
   their processes had disconnected.
2. Messages to a known-but-disconnected agent were labelled
   ``unknown_recipient``, the same as a nonexistent id.
``SimulationStatus`` semantics are deliberately unchanged; the task outcome is
derived separately by ``summarize_outcome``.
"""

import os
import time
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless UI tests

from gridworld.communication.evaluation import RawClient
from gridworld.communication.protocol import MessageType
from gridworld.communication.server import SimulationServer
from gridworld.environment import GridEnvironment
from gridworld.multi_agent_evaluation import scenario_independent
from gridworld.simulation import Simulation, SimulationStatus, TaskOutcome, summarize_outcome

T = MessageType


def run(sim: Simulation, limit: int = 200) -> None:
    for _ in range(limit):
        sim.tick()
        if sim.status is not SimulationStatus.RUNNING:
            return


def corridor(length: int) -> GridEnvironment:
    env = GridEnvironment(2, length)
    for c in range(length):
        env.add_obstacle((1, c))
    return env


class TestSummarizeOutcome(unittest.TestCase):
    def test_all_arrived(self) -> None:
        sim = Simulation(GridEnvironment(4, 4))
        sim.add_agent((0, 0), (0, 3))
        sim.add_agent((3, 0), (3, 3))
        sim.plan()
        run(sim)
        s = summarize_outcome(sim)
        self.assertEqual(sim.status, SimulationStatus.COMPLETED)
        self.assertEqual(s.outcome, TaskOutcome.ALL_ARRIVED)
        self.assertTrue(s.success)
        self.assertEqual(s.arrived, ("A1", "A2"))

    def test_unreachable_is_incomplete_not_completed(self) -> None:
        env = GridEnvironment(3, 3)
        env.add_obstacle((1, 2))
        env.add_obstacle((2, 1))
        sim = Simulation(env)
        sim.add_agent((0, 0), (0, 1))
        sim.add_agent((1, 0), (2, 2))  # sealed goal
        sim.plan()
        run(sim)
        s = summarize_outcome(sim)
        self.assertEqual(sim.status, SimulationStatus.COMPLETED)  # lifecycle unchanged (V3 semantics)
        self.assertEqual(s.outcome, TaskOutcome.INCOMPLETE)
        self.assertFalse(s.success)
        self.assertEqual((s.arrived, s.unreachable), (("A1",), ("A2",)))
        self.assertIn("Finished incomplete: 1/2 arrived", s.label())
        self.assertIn("1 unreachable (A2)", s.not_arrived_detail())

    def test_unavailable_agent_never_counts_as_arrived(self) -> None:
        sim = Simulation(GridEnvironment(4, 4))
        sim.add_agent((0, 0), (0, 3))
        sim.add_agent((3, 0), (3, 3))
        sim.plan()
        sim.get("A2").invalidate_plan()  # what the server does when a process disconnects
        run(sim)
        s = summarize_outcome(sim, unavailable=["A2"])
        self.assertEqual(s.outcome, TaskOutcome.INCOMPLETE)
        self.assertEqual((s.arrived, s.unavailable), (("A1",), ("A2",)))
        self.assertIn("1 disconnected (A2)", s.not_arrived_detail())

    def test_agent_that_arrived_before_disconnecting_still_arrived(self) -> None:
        sim = Simulation(GridEnvironment(3, 3))
        sim.add_agent((0, 0), (0, 1))
        sim.plan()
        run(sim)
        s = summarize_outcome(sim, unavailable=["A1"])
        self.assertEqual((s.outcome, s.arrived, s.unavailable), (TaskOutcome.ALL_ARRIVED, ("A1",), ()))

    def test_waiting_for_replanning_is_not_terminal(self) -> None:
        sim = Simulation(GridEnvironment(5, 5))
        sim.add_agent((0, 0), (0, 4))
        sim.plan()
        sim.add_obstacle((3, 3))  # any edit invalidates every plan at the next tick
        sim.tick()
        s = summarize_outcome(sim)
        self.assertEqual(sim.status, SimulationStatus.COMPLETED)
        self.assertEqual((s.outcome, s.awaiting_plan), (TaskOutcome.AWAITING_PLAN, ("A1",)))

    def test_running_and_stuck(self) -> None:
        sim = Simulation(corridor(6))
        sim.add_agent((0, 0), (0, 5))
        sim.add_agent((0, 5), (0, 0))
        sim.plan()
        sim.tick()
        self.assertEqual(summarize_outcome(sim).outcome, TaskOutcome.IN_PROGRESS)
        run(sim)
        self.assertEqual(summarize_outcome(sim).outcome, TaskOutcome.STUCK)

    def test_no_goal_is_reported(self) -> None:
        sim = Simulation(GridEnvironment(3, 3))
        sim.add_agent((0, 0))
        sim.tick()
        s = summarize_outcome(sim)
        self.assertEqual((s.outcome, s.no_goal), (TaskOutcome.INCOMPLETE, ("A1",)))


class TestRecipientLabels(unittest.TestCase):
    def test_disconnected_recipient_is_unavailable_not_unknown(self) -> None:
        sim = scenario_independent(3).build()
        server = SimulationServer(sim)
        host, port = server.start()
        try:
            a1, a2 = RawClient(host, port, "A1"), RawClient(host, port, "A2")
            a1.send(T.REGISTER, {"pid": 1, "algorithm": "A*"})
            a2.send(T.REGISTER, {"pid": 2, "algorithm": "A*"})
            self.assertTrue(server.wait_for_registration(["A1", "A2"], timeout=5))
            a2.close()
            self.assertTrue(server.wait_until(lambda: server.links["A2"].status == "disconnected", 5))
            a1.send(T.AGENT_MESSAGE, {"kind": "status", "data": {}}, recipient="A2")  # disconnected
            a1.send(T.AGENT_MESSAGE, {"kind": "status", "data": {}}, recipient="A3")  # never connected
            a1.send(T.AGENT_MESSAGE, {"kind": "status", "data": {}}, recipient="A9")  # does not exist
            server.wait_until(lambda: sum(server.metrics.rejected.values()) >= 3, 5)
            self.assertEqual(server.metrics.rejected["recipient_unavailable"], 2)
            self.assertEqual(server.metrics.rejected["unknown_recipient"], 1)
            a1.close()
        finally:
            server.stop()


class TestUiReporting(unittest.TestCase):
    """The real UI classes, headless (SDL dummy driver)."""

    @classmethod
    def setUpClass(cls) -> None:
        import pygame
        pygame.init()
        pygame.display.set_mode((10, 10))

    def test_multi_agent_ui_reports_incomplete_run(self) -> None:
        from gridworld.multi_app import MultiAgentApp
        app = MultiAgentApp(GridEnvironment(5, 5))
        app.init_fonts()
        env = app.env
        env.add_obstacle((3, 4))
        env.add_obstacle((4, 3))
        app.sim.add_agent((0, 0), (0, 2))
        app.sim.add_agent((2, 0), (4, 4))  # sealed goal: unreachable
        app.sim.plan()
        for _ in range(20):
            app.do_tick()
            if app.sim.status is not SimulationStatus.RUNNING:
                break
        self.assertTrue(app._message.startswith("Finished incomplete at tick"), app._message)
        self.assertNotIn("Completed", app._message)
        self.assertIn("1 unreachable (A2)", app._message)
        self.assertTrue(app._message_is_error)
        self.assertEqual(app.outcome().label(), "Finished incomplete: 1/2 arrived")

    def test_multi_agent_ui_reports_success(self) -> None:
        from gridworld.multi_app import MultiAgentApp
        app = MultiAgentApp(GridEnvironment(5, 5))
        app.init_fonts()
        app.sim.add_agent((0, 0), (0, 2))
        app.sim.plan()
        for _ in range(5):
            app.do_tick()
            if app.sim.status is not SimulationStatus.RUNNING:
                break
        self.assertEqual(app._message, "All 1 agents arrived at tick 2.")
        self.assertFalse(app._message_is_error)

    def test_networked_ui_never_counts_killed_agent_as_arrived(self) -> None:
        from gridworld.network_app import NetworkedApp
        app = NetworkedApp(GridEnvironment(20, 20))  # starts 4 agent processes
        try:
            app.init_fonts()

            def frames(cond, limit=30.0):
                end = time.monotonic() + limit
                while time.monotonic() < end and not cond():
                    app.update(1 / 30)
                    time.sleep(0.005)
                return cond()

            self.assertTrue(frames(lambda: app.server.summary()["responsive"] == 4))
            app.plan()
            self.assertTrue(frames(lambda: not app.planning))
            victim = app.manager.workers["A2"].process
            victim.kill()  # fault injection: process dies mid-run
            self.assertTrue(frames(lambda: app.server.links["A2"].status == "disconnected"))
            app.toggle_running()
            self.assertTrue(frames(lambda: app.sim.status is not SimulationStatus.RUNNING))
            s = app.outcome()
            self.assertEqual(s.outcome, TaskOutcome.INCOMPLETE)
            self.assertEqual(s.unavailable, ("A2",))
            self.assertNotIn("A2", s.arrived)
            self.assertIn("Finished incomplete", app._message)
            self.assertIn("1 disconnected (A2)", app._message)
            self.assertNotIn("Completed", app._message)
        finally:
            mgr = app.manager
            app.shutdown()
        self.assertFalse(any(mgr.alive().values()))


if __name__ == "__main__":
    unittest.main()
