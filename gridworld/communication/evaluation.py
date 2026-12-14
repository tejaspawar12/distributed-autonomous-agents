"""Communication evaluation: run V3 scenarios with agents as separate processes.

Reuses V3 ``MultiScenario`` definitions unchanged, so the in-process V3 run
(baseline A) and the networked V4 run (baseline B) get identical layouts,
starts, goals, algorithms, policies and collision rules. When every agent
answers in time the two must produce the *same move trace*; that is checked.

Phase timings (seconds unless noted, measured with perf_counter/monotonic on
the server):
  spawn_s        AgentProcessManager.start(): creating the OS processes
  startup_s      from spawn until every agent has connected and registered
                 (interpreter start, imports, TCP connect, REGISTER round trip)
  sync_s         server time to serialise and send all initial snapshots
  planning_s     PLAN_REQUEST sent -> every PLAN_RESULT received (wall)
  agent_plan_ms  sum of planning time the agents report (pure computation)
  collect_s      ticks: TICK_REQUEST sent -> all proposals in (or deadline)
  resolve_s      ticks: time inside Simulation.tick() (V3 conflict resolution)
  results_s      ticks: time to send TICK_RESULTs
  tick_ms        wall time per networked tick (median and p95)
  shutdown_s     server.stop() + process manager stop

Fault injection (scenarios F and G) deliberately makes runs slower; those
runs are reported separately and never mixed into performance figures.
"""

from __future__ import annotations

import os
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace

from gridworld.agent import AgentState
from gridworld.communication.metrics import CommMetrics
from gridworld.communication.process_manager import AgentProcessManager
from gridworld.communication.protocol import (
    HEADER,
    PROTOCOL_VERSION,
    SERVER_ID,
    Message,
    MessageFactory,
    MessageType,
    ProtocolError,
)
from gridworld.communication.server import SimulationServer
from gridworld.communication.transport import MessageConnection, connect
from gridworld.communication.worker import WorkerConfig
from gridworld.multi_agent_evaluation import MultiScenario, percentile, run_scenario
from gridworld.scheduling import SchedulingPolicy
from gridworld.simulation import SimulationStatus

T = MessageType


def _rss_mb_of(pids: list[int]) -> dict[int, float]:
    """Resident memory of live processes via `ps` (macOS/Linux)."""
    if not pids:
        return {}
    out = subprocess.run(["ps", "-o", "pid=,rss=", "-p", ",".join(map(str, pids))],
                         capture_output=True, text=True, check=False).stdout
    result = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2:
            result[int(parts[0])] = int(parts[1]) / 1024  # ps reports KiB
    return result


def _self_maxrss_mb() -> float:
    scale = 1 if sys.platform == "darwin" else 1024  # bytes on macOS, KiB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2**20


@dataclass
class NetworkedResult:
    scenario: str
    policy: str
    agents: int
    outcome: str = ""
    arrived: int = 0
    ticks: int = 0
    makespan: int | None = None
    total_moves: int = 0
    total_wait: int = 0
    rejected_moves: int = 0
    missed_proposals: int = 0
    invalidations: int = 0
    violations: int = 0
    trace: tuple = ()
    trace_matches_v3: bool | None = None
    server_pid: int = 0
    pids: dict = field(default_factory=dict)
    registered_pids_match: bool = False
    timings: dict = field(default_factory=dict)
    comm: dict = field(default_factory=dict)
    resources: dict = field(default_factory=dict)
    v3: dict = field(default_factory=dict)
    exit_report: dict = field(default_factory=dict)


def run_networked_scenario(
    scenario: MultiScenario,
    policy: SchedulingPolicy = SchedulingPolicy.FIXED,
    *,
    max_ticks: int = 2000,
    proposal_timeout: float = 2.0,
    plan_timeout: float = 15.0,
    faults: dict[str, dict] | None = None,
    inform_peers: bool = False,
    compare_v3: bool = True,
    keep_events: bool = False,
    log_path: str | None = None,
) -> NetworkedResult:
    faults = faults or {}
    out = NetworkedResult(scenario.name, policy.value, len(scenario.agents))
    sim = scenario.build(policy)
    metrics = CommMetrics(keep_all=keep_events, log_path=log_path)
    server = SimulationServer(sim, proposal_timeout=proposal_timeout, plan_timeout=plan_timeout,
                              metrics=metrics, sync_on_register=False)
    host, port = server.start()
    out.server_pid = server.pid
    manager = AgentProcessManager()
    cpu0, child0 = time.process_time(), resource.getrusage(resource.RUSAGE_CHILDREN)
    ids = list(sim.agent_ids)
    configs = []
    for i, aid in enumerate(ids):
        peers = (ids[(i + 1) % len(ids)],) if inform_peers and len(ids) > 1 else ()
        configs.append(replace(WorkerConfig(aid, host, port), inform_peers=peers, **faults.get(aid, {})))
    tm = out.timings
    try:
        t0 = time.perf_counter()
        out.pids = manager.start(configs)
        tm["spawn_s"] = time.perf_counter() - t0
        if not server.wait_for_registration(timeout=60):
            raise RuntimeError("not every agent registered in time")
        tm["startup_s"] = time.perf_counter() - t0
        out.registered_pids_match = all(server.links[a].pid == out.pids[a] for a in ids)

        t0 = time.perf_counter()
        sync_bytes = server.sync()
        tm["sync_s"] = time.perf_counter() - t0
        tm["sync_bytes"] = sync_bytes

        t0 = time.perf_counter()
        server.plan()
        tm["planning_s"] = time.perf_counter() - t0
        tm["agent_plan_ms"] = sum(r["planning_ms"] for r in server.last_plan_results.values())

        pending = sorted(scenario.events, key=lambda e: e.before_tick)
        trace, tick_ms = [], []
        while sim.tick_count < max_ticks:
            while pending and pending[0].before_tick == sim.tick_count:
                for cell in pending.pop(0).cells:
                    server.add_obstacle(cell)
            t0 = time.perf_counter()
            result = server.run_tick()
            tick_ms.append((time.perf_counter() - t0) * 1000)
            trace.append(tuple((m.agent_id, m.target) for m in result.moves))
            if result.invalidated:
                t0 = time.perf_counter()
                server.plan([a for a in result.invalidated if server.links[a].status == "connected"])
                tm["planning_s"] += time.perf_counter() - t0
            if all(a.state is AgentState.ARRIVED for a in sim.agents):
                out.makespan = sim.tick_count
                break
            if sim.status is SimulationStatus.COMPLETED:
                break
            if sim.status is SimulationStatus.STUCK and not pending:
                break

        live = [p for a, p in out.pids.items() if manager.alive().get(a)]
        rss = _rss_mb_of(live)
        out.resources = {
            "server_maxrss_mb": _self_maxrss_mb(),
            "worker_rss_mb_median": statistics.median(rss.values()) if rss else 0.0,
            "worker_rss_mb_total": sum(rss.values()),
            "server_cpu_s": time.process_time() - cpu0,
        }
        tm.update({k: v for k, v in server.timings.items()})
        tm["tick_ms_median"] = statistics.median(tick_ms) if tick_ms else 0.0
        tm["tick_ms_p95"] = percentile(tick_ms, 95)
        tm["ticks_wall_s"] = sum(tick_ms) / 1000
    finally:
        t0 = time.perf_counter()
        server.stop()
        out.exit_report = manager.stop(timeout=5)
        tm["shutdown_s"] = time.perf_counter() - t0
        child1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        out.resources["workers_cpu_s"] = (child1.ru_utime + child1.ru_stime) - (child0.ru_utime + child0.ru_stime)

    agents = sim.agents
    s = sim.stats
    out.arrived = sum(a.state is AgentState.ARRIVED for a in agents)
    if out.arrived == len(agents):
        out.outcome = "COMPLETED"
    elif sim.status is SimulationStatus.STUCK:
        out.outcome = "STUCK"
    elif sim.status is SimulationStatus.COMPLETED:
        out.outcome = "FINISHED_INCOMPLETE"  # no plans left (unreachable or disconnected agents)
    else:
        out.outcome = "TICK_LIMIT"
    out.ticks = sim.tick_count
    out.total_moves = s.moves
    out.total_wait = sum(a.waiting_ticks for a in agents)
    out.rejected_moves = s.rejected_proposals
    out.missed_proposals = s.missed_proposals
    out.invalidations = s.invalidations
    out.violations = s.collision_violations
    out.trace = tuple(trace)
    m = metrics
    n_tick, tick_med, tick_p95 = m.latency_summary("tick")
    n_hb, hb_med, hb_p95 = m.latency_summary("heartbeat")
    _, plan_med, plan_p95 = m.latency_summary("plan")
    total_wall = tm.get("planning_s", 0) + tm.get("ticks_wall_s", 0)
    out.comm = {
        "messages_sent": m.messages_sent, "messages_received": m.messages_received,
        "bytes_sent": m.bytes_sent, "bytes_received": m.bytes_received,
        "rejected": dict(m.rejected), "timeouts": m.timeouts,
        "encode_ms": m.encode_s * 1000, "decode_ms": m.decode_s * 1000,
        "tick_rtt_ms_median": tick_med, "tick_rtt_ms_p95": tick_p95, "tick_rtt_samples": n_tick,
        "plan_rtt_ms_median": plan_med, "plan_rtt_ms_p95": plan_p95,
        "heartbeat_rtt_ms_median": hb_med, "heartbeat_samples": n_hb,
        "messages_per_s": (m.messages_sent + m.messages_received) / total_wall if total_wall else 0.0,
        "agent_messages_routed": server.agent_messages_routed,
        "sent_by_type": dict(m.sent_by_type), "received_by_type": dict(m.received_by_type),
        "events": list(m.all_events) if m.all_events is not None else None,
    }
    if compare_v3:
        t0 = time.perf_counter()
        v3 = run_scenario(scenario, policy, max_ticks=max_ticks)
        out.v3 = {"wall_s": time.perf_counter() - t0, "planning_ms": v3.planning_ms,
                  "tick_ms_median": v3.median_tick_ms, "tick_ms_p95": v3.p95_tick_ms,
                  "outcome": v3.outcome, "ticks": v3.ticks}
        out.trace_matches_v3 = out.trace == v3.trace
    return out


# --------------------------------------------------------------------------- #
# Controlled protocol probe (scenario H)
# --------------------------------------------------------------------------- #
class RawClient:
    """A hand-driven test client that can send valid, invalid and hostile messages."""

    def __init__(self, host: str, port: int, agent_id: str) -> None:
        self.conn: MessageConnection = connect(host, port)
        self.factory = MessageFactory(agent_id)
        self.agent_id = agent_id
        self.inbox: list[Message] = []

    def send(self, message_type, payload=None, *, recipient=SERVER_ID, sender=None, **env) -> Message:
        m = self.factory.make(message_type, recipient, payload, **env)
        if sender is not None:
            m = replace(m, sender_id=sender)
        self.conn.send(m)
        return m

    def send_dict(self, data: dict) -> None:
        import json
        body = json.dumps(data).encode()
        self.conn.send_raw(HEADER.pack(len(body)) + body)

    def send_frame(self, body: bytes) -> None:
        self.conn.send_raw(HEADER.pack(len(body)) + body)

    def drain(self, timeout: float = 0.2) -> list[Message]:
        got = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                items = self.conn.receive(0.05)
            except ConnectionError:
                break
            got.extend(i for i in items if not isinstance(i, ProtocolError))
        self.inbox.extend(got)
        return got

    def close(self) -> None:
        self.conn.close()


def run_protocol_probe(scenario: MultiScenario) -> dict:
    """Drive a server with one real worker (first agent) and one raw client
    (second agent) that sends malformed, unauthorized, stale, late and
    duplicate messages. Returns what the server rejected and safety facts."""
    sim = scenario.build()
    a_real, a_raw = sim.agent_ids[0], sim.agent_ids[1]
    server = SimulationServer(sim, proposal_timeout=1.0)
    host, port = server.start()
    manager = AgentProcessManager()
    facts: dict = {}
    try:
        manager.start([WorkerConfig(a_real, host, port)])
        raw = RawClient(host, port, a_raw)

        def pump(t: float = 0.15) -> None:
            end = time.monotonic() + t
            while time.monotonic() < end:
                server.poll(0.02)

        # 1-4: malformed before registration (frames are intact, so the connection survives)
        raw.send_frame(b"this is not json")
        raw.send_frame(b"\xff\xfe\xfd")
        raw.send_dict({"protocol_version": PROTOCOL_VERSION, "message_type": "TELEPORT"})
        raw.send_dict({"protocol_version": 99, "message_type": "REGISTER"})
        pump()
        # 5: register properly
        raw.send(T.REGISTER, {"pid": os.getpid(), "algorithm": "A*"})
        pump()
        server.wait_for_registration(timeout=15)
        server.sync()
        # 6-7: impersonation and server-only message types
        raw.send(T.MOVE_PROPOSAL, {"target": None}, sender=a_real, tick_id=1, environment_version=0)
        raw.send(T.TICK_RESULT, {"outcome": "MOVED", "position": [0, 0], "reason": None, "state": "x"},
                 tick_id=1)
        # 8: a second connection claiming an already-connected identity
        imposter = RawClient(host, port, a_real)
        imposter.send(T.REGISTER, {"pid": 1, "algorithm": "A*"})
        pump()
        imposter.close()

        # 9: planning with a bogus path, then a valid one
        agent = sim.get(a_raw)
        server.begin_planning([a_raw])
        pump()
        req = next(m for m in raw.drain() if m.message_type is T.PLAN_REQUEST)
        bogus = [list(agent.position), [agent.goal[0], agent.goal[1]]]  # a teleport
        raw.send(T.PLAN_RESULT, {"found": True, "path": bogus, "planning_ms": 0.1, "nodes_explored": 1},
                 environment_version=sim.env.version, correlation_id=req.message_id)
        pump()
        server.finish_planning()
        from gridworld.pathfinding import bfs
        server.begin_planning()
        pump()
        reqs = [m for m in raw.drain() if m.message_type is T.PLAN_REQUEST]
        good = bfs(sim.env, agent.position, agent.goal)
        raw.send(T.PLAN_RESULT, {"found": True, "path": [list(c) for c in good.path], "planning_ms": 0.1,
                                 "nodes_explored": 1}, environment_version=sim.env.version,
                 correlation_id=reqs[-1].message_id)
        server.wait_until(server.planning_done, 10)
        server.finish_planning()
        facts["raw_agent_has_plan"] = agent.has_plan

        # 10: one tick with stale version, a valid proposal, and two kinds of duplicate
        start_pos = agent.position
        server.begin_tick()
        pump()
        treq = next(m for m in raw.drain() if m.message_type is T.TICK_REQUEST)
        target = list(agent.next_move())
        raw.send(T.MOVE_PROPOSAL, {"target": target}, tick_id=treq.tick_id,
                 environment_version=sim.env.version + 7, correlation_id=treq.message_id)
        valid = raw.send(T.MOVE_PROPOSAL, {"target": target}, tick_id=treq.tick_id,
                         environment_version=sim.env.version, correlation_id=treq.message_id)
        raw.conn.send(valid)  # exact duplicate (same message_id)
        raw.send(T.MOVE_PROPOSAL, {"target": target}, tick_id=treq.tick_id,
                 environment_version=sim.env.version, correlation_id=treq.message_id)
        server.wait_until(server.tick_ready, 5)
        pump()
        r1 = server.finish_tick()
        facts["raw_moved_once"] = (manhattan_steps := abs(agent.position[0] - start_pos[0])
                                   + abs(agent.position[1] - start_pos[1])) == 1
        facts["raw_steps_taken"] = agent.steps_taken
        # 11: a proposal for the tick that has already finished (late)
        raw.send(T.MOVE_PROPOSAL, {"target": list(agent.next_move() or agent.position)},
                 tick_id=r1.tick, environment_version=sim.env.version, correlation_id=treq.message_id)
        pump()
        # 12: oversized frame header -> server must drop only this connection
        raw.conn.send_raw(HEADER.pack(1 << 30))
        pump(0.3)
        facts["raw_disconnected"] = server.links[a_raw].status == "disconnected"
        facts["raw_cell_still_occupied"] = sim.agent_at(agent.position) is agent
        # The server must still serve the real worker normally.
        r2 = server.run_tick()
        facts["server_still_serving"] = any(m.agent_id == a_real for m in r2.moves) or \
            sim.get(a_real).state is AgentState.ARRIVED
        facts["violations"] = sim.stats.collision_violations
        facts["rejected"] = dict(server.metrics.rejected)
        facts["manhattan_steps"] = manhattan_steps
        raw.close()
    finally:
        server.stop()
        facts["exit_report"] = manager.stop(timeout=5)
    return facts
