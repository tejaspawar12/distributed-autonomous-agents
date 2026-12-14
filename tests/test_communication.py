"""Worker, process-management and end-to-end tests over real localhost TCP.

Integration tests launch real agent processes ('spawn') and compare the
networked run against the in-process V3 run of the same scenario: with every
agent answering in time, the committed move traces must be identical.
Waiting is always bounded (deadlines, events), never fixed sleeps.
"""

import os
import time
import unittest

from gridworld.agent import AgentState
from gridworld.communication.evaluation import RawClient, run_networked_scenario, run_protocol_probe
from gridworld.communication.process_manager import AgentProcessManager
from gridworld.communication.protocol import MessageFactory, MessageType, decode, encode
from gridworld.communication.server import SimulationServer
from gridworld.communication.worker import AgentWorker, WorkerConfig
from gridworld.multi_agent_evaluation import (
    scenario_dynamic_obstacle,
    scenario_four_way_intersection,
    scenario_head_on,
    scenario_independent,
    scenario_intersection,
    scenario_one_way_bottleneck,
)
from gridworld.pathfinding import bfs, is_valid_path
from gridworld.scheduling import SchedulingPolicy
from gridworld.simulation import SimulationStatus, find_violations

T = MessageType


class FakeConn:
    """Captures what a worker sends, round-tripping through the real codec."""

    def __init__(self) -> None:
        self.sent = []

    def send(self, m):
        self.sent.append(decode(encode(m)[4:]))

    def last(self, message_type):
        return [m for m in self.sent if m.message_type is message_type][-1]


class TestWorkerLogic(unittest.TestCase):
    """AgentWorker message handling without sockets or processes."""

    def setUp(self) -> None:
        self.w = AgentWorker(WorkerConfig("A1", "127.0.0.1", 1))
        self.w.conn = FakeConn()
        self.s = MessageFactory("SERVER")
        self.w.handle(self.s.make(T.ENVIRONMENT_SNAPSHOT, "A1", {
            "rows": 3, "cols": 4, "obstacles": [[1, 1]], "position": [0, 0], "goal": [2, 3],
            "algorithm": "BFS"}, environment_version=5))

    def test_snapshot_builds_private_environment(self) -> None:
        self.assertEqual((self.w.env.rows, self.w.env.cols, self.w.env_version), (3, 4, 5))
        self.assertTrue(self.w.env.is_obstacle((1, 1)))
        self.assertEqual((self.w.agent.position, self.w.agent.goal, self.w.algorithm), ((0, 0), (2, 3), "BFS"))

    def test_plan_result_is_valid_and_versioned(self) -> None:
        req = self.s.make(T.PLAN_REQUEST, "A1", {}, environment_version=5)
        self.w.handle(req)
        res = self.w.conn.last(T.PLAN_RESULT)
        path = [tuple(c) for c in res.payload["path"]]
        self.assertTrue(res.payload["found"])
        self.assertTrue(is_valid_path(self.w.env, path, (0, 0), (2, 3)))
        self.assertEqual((res.environment_version, res.correlation_id), (5, req.message_id))

    def test_stale_plan_request_refused(self) -> None:
        self.w.handle(self.s.make(T.PLAN_REQUEST, "A1", {}, environment_version=4))
        self.assertEqual(self.w.conn.last(T.ERROR).payload["code"], "CANNOT_PLAN")

    def test_proposal_then_authoritative_result(self) -> None:
        self.w.handle(self.s.make(T.PLAN_REQUEST, "A1", {}, environment_version=5))
        nxt = list(self.w.agent.next_move())
        req = self.s.make(T.TICK_REQUEST, "A1", {}, tick_id=1, environment_version=5)
        self.w.handle(req)
        prop = self.w.conn.last(T.MOVE_PROPOSAL)
        self.assertEqual((prop.payload["target"], prop.tick_id, prop.correlation_id), (nxt, 1, req.message_id))
        self.assertEqual(self.w.agent.position, (0, 0))  # proposing does not move
        self.w.handle(self.s.make(T.TICK_RESULT, "A1", {"outcome": "REJECTED", "position": [0, 0],
                                                         "reason": "vertex", "state": "Ready"}, tick_id=1))
        self.assertEqual((self.w.agent.position, self.w.agent.waiting_ticks), ((0, 0), 1))
        self.w.handle(self.s.make(T.TICK_RESULT, "A1", {"outcome": "MOVED", "position": nxt,
                                                         "reason": None, "state": "Moving"}, tick_id=2))
        self.assertEqual(list(self.w.agent.position), nxt)

    def test_server_position_wins_on_mismatch(self) -> None:
        self.w.handle(self.s.make(T.TICK_RESULT, "A1", {"outcome": "IDLE", "position": [2, 0],
                                                         "reason": None, "state": "Idle"}, tick_id=1))
        self.assertEqual((self.w.agent.position, self.w.position_mismatches), ((2, 0), 1))

    def test_heartbeat_and_agent_message_replies(self) -> None:
        hb = self.s.make(T.HEARTBEAT, "A1", {"seq": 7})
        self.w.handle(hb)
        ack = self.w.conn.last(T.HEARTBEAT_ACK)
        self.assertEqual((ack.payload["seq"], ack.correlation_id), (7, hb.message_id))
        msg = MessageFactory("A2").make(T.AGENT_MESSAGE, "A1", {"kind": "intention", "data": {"next": [1, 2]}})
        self.w.handle(msg)
        self.assertEqual(self.w.peer_info["A2"], {"kind": "intention", "next": [1, 2]})
        back = self.w.conn.last(T.MESSAGE_ACK)
        self.assertEqual((back.recipient_id, back.correlation_id), ("A2", msg.message_id))
        self.assertEqual(self.w.handle(self.s.make(T.SHUTDOWN, "A1", {"reason": "bye"})), "exit")


class TestProcessesAndEquivalence(unittest.TestCase):
    def test_independent_processes_with_distinct_pids(self) -> None:
        r = run_networked_scenario(scenario_independent(4), compare_v3=True)
        pids = list(r.pids.values())
        self.assertEqual(len(set(pids)), 4)
        self.assertNotIn(os.getpid(), pids)
        self.assertNotIn(r.server_pid, pids)
        self.assertTrue(r.registered_pids_match)  # PID reported over TCP == PID we spawned
        self.assertEqual({v["how"] for v in r.exit_report.values()}, {"exited"})
        self.assertEqual({v["exitcode"] for v in r.exit_report.values()}, {0})
        self.assertEqual((r.outcome, r.makespan), ("COMPLETED", 19))
        self.assertTrue(r.trace_matches_v3)

    def test_networked_traces_equal_in_process_v3(self) -> None:
        cases = [
            (scenario_intersection(), SchedulingPolicy.FIXED),       # vertex + following
            (scenario_intersection(), SchedulingPolicy.ROUND_ROBIN),
            (scenario_four_way_intersection(), SchedulingPolicy.FIXED),  # vertex, edge, circular wait
            (scenario_four_way_intersection(), SchedulingPolicy.ROUND_ROBIN),
            (scenario_head_on(), SchedulingPolicy.FIXED),           # V3 deadlock still reported
            (scenario_one_way_bottleneck(5), SchedulingPolicy.FIXED),  # occupied/following queue
            (scenario_dynamic_obstacle(), SchedulingPolicy.FIXED),  # resync + replanning
        ]
        for scenario, policy in cases:
            with self.subTest(scenario.name, policy=policy.value):
                r = run_networked_scenario(scenario, policy)
                self.assertTrue(r.trace_matches_v3)
                self.assertEqual(r.outcome, r.v3["outcome"])
                self.assertEqual(r.violations, 0)
                self.assertEqual(r.comm["rejected"], {})
                if scenario.events:
                    self.assertEqual(r.invalidations, 4)

    def test_invariants_after_every_networked_tick(self) -> None:
        sim = scenario_four_way_intersection().build()
        server = SimulationServer(sim)
        host, port = server.start()
        with AgentProcessManager() as manager:
            manager.start([WorkerConfig(a, host, port) for a in sim.agent_ids])
            self.assertTrue(server.wait_for_registration(timeout=30))
            server.plan()
            for _ in range(20):
                before = {a.agent_id: a.position for a in sim.agents}
                server.run_tick()
                self.assertEqual(find_violations(sim.env, sim.agents, before), [])
                if sim.status is not SimulationStatus.RUNNING:
                    break
            self.assertEqual(sim.status, SimulationStatus.STUCK)
            server.stop()


class TestFailures(unittest.TestCase):
    def test_crashed_agent_keeps_its_cell(self) -> None:
        sim = scenario_one_way_bottleneck(5).build()
        server = SimulationServer(sim, proposal_timeout=2.0)
        host, port = server.start()
        manager = AgentProcessManager()
        try:
            cfgs = [WorkerConfig(a, host, port, crash_at_tick=4 if a == "A3" else None) for a in sim.agent_ids]
            manager.start(cfgs)
            self.assertTrue(server.wait_for_registration(timeout=30))
            server.plan()
            for _ in range(60):
                before = {a.agent_id: a.position for a in sim.agents}
                result = server.run_tick()
                self.assertEqual(find_violations(sim.env, sim.agents, before), [])
                if server.links["A3"].status == "disconnected":
                    crash_cell = sim.get("A3").position
                    self.assertNotIn(crash_cell, [m.target for m in result.moves])
                if sim.status is not SimulationStatus.RUNNING:
                    break
            self.assertEqual(server.links["A3"].status, "disconnected")
            self.assertEqual(server.health("A3"), "disconnected")
            self.assertFalse(sim.get("A3").has_plan)
            self.assertIs(sim.agent_at(sim.get("A3").position), sim.get("A3"))  # still occupies
            self.assertGreaterEqual(server.arrived(), 1)  # the others kept being served
        finally:
            server.stop()
            report = manager.stop(timeout=5)
        self.assertEqual(report["A3"]["exitcode"], 17)

    def test_late_proposals_rejected_not_applied_later(self) -> None:
        r = run_networked_scenario(scenario_independent(3), proposal_timeout=0.2,
                                   faults={"A2": {"delay_at_tick": 3, "delay_seconds": 0.6}})
        self.assertGreaterEqual(r.comm["timeouts"], 1)
        self.assertGreaterEqual(r.comm["rejected"].get("late", 0), 1)
        self.assertEqual(r.outcome, "COMPLETED")
        self.assertGreater(r.makespan, 19)  # A2 lost ticks; it never jumped ahead
        self.assertEqual(r.violations, 0)

    def test_duplicate_proposals_move_once(self) -> None:
        dup = {"duplicate_proposals": True}
        r = run_networked_scenario(scenario_independent(3), faults={a: dup for a in ("A1", "A2", "A3")})
        self.assertTrue(r.trace_matches_v3)  # each agent moved exactly as in V3
        rejected = r.comm["rejected"]
        # Every accepted proposal was followed by two copies; each is refused as
        # a duplicate, or as late if it arrives after its tick already closed.
        self.assertEqual(rejected.get("duplicate", 0) + rejected.get("late", 0), 2 * r.total_moves)

    def test_protocol_probe(self) -> None:
        facts = run_protocol_probe(scenario_independent(2))
        rej = facts["rejected"]
        self.assertEqual(rej["invalid"], 5)  # bad JSON, bad UTF-8, unknown type, bad version, oversized
        self.assertEqual(rej["unauthorized"], 2)  # impersonation + server-only message type
        self.assertEqual(rej["duplicate"], 2)  # exact copy + second proposal for the same tick
        for reason in ("duplicate_registration", "bad_plan", "stale_version", "late"):
            self.assertEqual(rej.get(reason, 0), 1, reason)
        self.assertTrue(facts["raw_moved_once"])
        self.assertEqual(facts["raw_steps_taken"], 1)
        self.assertTrue(facts["raw_disconnected"])
        self.assertTrue(facts["raw_cell_still_occupied"])
        self.assertTrue(facts["server_still_serving"])
        self.assertEqual(facts["violations"], 0)


class TestLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.sim = scenario_independent(2).build()
        self.server = SimulationServer(self.sim, heartbeat_interval=0.1, heartbeat_timeout=0.4)
        self.host, self.port = self.server.start()

    def tearDown(self) -> None:
        self.server.stop()

    def pump(self, seconds: float = 0.2) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.server.poll(0.02)

    def test_reconnect_resyncs_from_authoritative_state(self) -> None:
        raw = RawClient(self.host, self.port, "A1")
        raw.send(T.REGISTER, {"pid": 1, "algorithm": "A*"})
        self.assertTrue(self.server.wait_for_registration(["A1"], timeout=5))
        agent = self.sim.get("A1")
        self.server.begin_planning(["A1"])
        self.pump()
        req = next(m for m in raw.drain() if m.message_type is T.PLAN_REQUEST)
        path = bfs(self.sim.env, agent.position, agent.goal).path
        raw.send(T.PLAN_RESULT, {"found": True, "path": [list(c) for c in path], "planning_ms": 0.1,
                                 "nodes_explored": 1}, environment_version=self.sim.env.version,
                 correlation_id=req.message_id)
        self.server.wait_until(self.server.planning_done, 5)
        self.server.finish_planning()
        self.server.begin_tick()
        self.pump()
        treq = next(m for m in raw.drain() if m.message_type is T.TICK_REQUEST)
        # a legal-looking move that is not the declared plan's next cell is refused
        raw.send(T.MOVE_PROPOSAL, {"target": [1, 0]}, tick_id=treq.tick_id,
                 environment_version=self.sim.env.version, correlation_id=treq.message_id)
        raw.send(T.MOVE_PROPOSAL, {"target": list(agent.next_move())}, tick_id=treq.tick_id,
                 environment_version=self.sim.env.version, correlation_id=treq.message_id)
        # a proposal for a future tick is refused as stale
        raw.send(T.MOVE_PROPOSAL, {"target": None}, tick_id=treq.tick_id + 5,
                 environment_version=self.sim.env.version)
        self.server.wait_until(self.server.tick_ready, 5)
        self.pump(0.1)
        self.server.finish_tick()
        self.assertEqual(agent.position, (0, 1))
        self.pump(0.1)
        result = next(m for m in raw.drain() if m.message_type is T.TICK_RESULT)
        accepted = [e for e in self.server.metrics.recent
                    if e.message_type == "MOVE_PROPOSAL" and e.outcome == "ok"][-1]
        self.assertEqual(result.correlation_id, accepted.message_id)  # traceable end to end
        self.assertEqual(result.payload["outcome"], "MOVED")
        self.assertEqual(self.server.metrics.rejected["stale_tick"], 1)
        self.assertEqual(self.server.metrics.rejected["plan_mismatch"], 1)

        raw.close()  # connection drops
        self.assertTrue(self.server.wait_until(lambda: self.server.links["A1"].status == "disconnected", 5))
        self.assertFalse(agent.has_plan)
        again = RawClient(self.host, self.port, "A1")
        again.send(T.REGISTER, {"pid": 2, "algorithm": "A*"})
        self.assertTrue(self.server.wait_for_registration(["A1"], timeout=5))
        self.pump()
        snap = next(m for m in again.drain() if m.message_type is T.ENVIRONMENT_SNAPSHOT)
        self.assertEqual(snap.payload["position"], [0, 1])  # authoritative, not the old start
        self.assertEqual(self.server.links["A1"].reconnects, 1)
        self.assertEqual(self.server.links["A1"].pid, 2)
        again.close()

    def test_heartbeat_health_states(self) -> None:
        self.assertEqual(self.server.health("A1"), "waiting")
        with AgentProcessManager() as manager:
            manager.start([WorkerConfig("A1", self.host, self.port)])
            silent = RawClient(self.host, self.port, "A2")  # registers but never answers heartbeats
            silent.send(T.REGISTER, {"pid": 3, "algorithm": "A*"})
            self.assertTrue(self.server.wait_for_registration(timeout=30))
            self.assertTrue(self.server.wait_until(lambda: self.server.health("A2") == "unresponsive", 5))
            self.assertEqual(self.server.health("A1"), "responsive")
            self.assertGreater(self.server.metrics.latency_summary("heartbeat")[0], 0)
            silent.close()
            self.assertTrue(self.server.wait_until(lambda: self.server.health("A2") == "disconnected", 5))
            self.server.stop()

    def test_agent_messages_routed_and_acknowledged(self) -> None:
        self.server.stop()
        r = run_networked_scenario(scenario_independent(4), inform_peers=True)
        got = r.comm["received_by_type"]
        self.assertGreater(got.get("AGENT_MESSAGE", 0), 0)
        self.assertGreater(got.get("MESSAGE_ACK", 0), 0)
        self.assertEqual(r.comm["agent_messages_routed"], got["AGENT_MESSAGE"] + got["MESSAGE_ACK"])
        self.assertTrue(r.trace_matches_v3)  # informational only: navigation unchanged
        self.server = SimulationServer(self.sim)
        self.server.start()

    def test_unknown_recipient_and_unknown_agent(self) -> None:
        raw = RawClient(self.host, self.port, "A1")
        raw.send(T.REGISTER, {"pid": 1, "algorithm": "A*"})
        peer = RawClient(self.host, self.port, "A2")
        peer.send(T.REGISTER, {"pid": 2, "algorithm": "A*"})
        self.assertTrue(self.server.wait_for_registration(timeout=5))
        raw.send(T.AGENT_MESSAGE, {"kind": "status", "data": {}}, recipient="A9")
        note = raw.send(T.AGENT_MESSAGE, {"kind": "intention", "data": {"next": [0, 1]}}, recipient="A2")
        raw.conn.send(note)  # exact duplicate: must be routed only once
        self.pump(0.3)
        routed = [m for m in peer.drain() if m.message_type is T.AGENT_MESSAGE]
        self.assertEqual([m.message_id for m in routed], [note.message_id])
        self.assertEqual(routed[0].sender_id, "A1")  # original sender preserved
        self.assertEqual(self.server.metrics.rejected["duplicate"], 1)
        peer.close()
        stranger = RawClient(self.host, self.port, "Z1")
        stranger.send(T.REGISTER, {"pid": 1, "algorithm": "A*"})
        self.pump(0.3)
        self.assertEqual(self.server.metrics.rejected["unknown_recipient"], 1)
        self.assertEqual(self.server.metrics.rejected["unknown_agent"], 1)
        raw.close()
        stranger.close()

    def test_manager_escalates_when_workers_do_not_exit(self) -> None:
        manager = AgentProcessManager()
        manager.start([WorkerConfig(a, self.host, self.port) for a in self.sim.agent_ids])
        self.assertTrue(self.server.wait_for_registration(timeout=30))
        report = manager.stop(timeout=0.2)  # server still running: workers would wait forever
        self.assertEqual({v["how"] for v in report.values()}, {"terminated"})
        self.assertFalse(any(manager.alive().values()))


if __name__ == "__main__":
    unittest.main()
