"""Agent worker: one autonomous agent running in its own operating-system process.

The worker owns private memory: a local copy of the environment rebuilt from
the last ENVIRONMENT_SNAPSHOT, and a local ``Agent`` (reused from V2/V3) that
plans with the assigned algorithm. It never sees the server's objects; it only
exchanges protocol messages over its TCP connection.

Its local position changes only when a TICK_RESULT says the server committed
the move. A proposal is a request, not a fact.

Single-threaded loop: wait (bounded) for messages, handle each in order,
reply. If the server goes away (connection closed) or nothing arrives for
``idle_timeout`` seconds, the worker exits, so it cannot be orphaned.

Fault injection (tests and the fault scenarios of the communication benchmark
only; never used in normal runs): ``delay_at_tick`` sleeps before proposing,
``crash_at_tick`` exits abruptly, ``duplicate_proposals`` resends proposals.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from gridworld.agent import Agent, AgentError
from gridworld.communication.protocol import (
    SERVER_ID,
    MessageFactory,
    MessageType,
    ProtocolError,
    to_position,
)
from gridworld.communication.transport import ConnectionClosed, MessageConnection, connect
from gridworld.environment import GridEnvironment

T = MessageType


@dataclass(frozen=True)
class WorkerConfig:
    agent_id: str
    host: str
    port: int
    algorithm: str = "A*"  # reported at registration; the server's snapshot assigns the planner
    inform_peers: tuple[str, ...] = ()  # send informational status messages to these agents
    idle_timeout: float = 30.0
    # --- fault injection ---
    delay_at_tick: int | None = None
    delay_seconds: float = 0.0
    crash_at_tick: int | None = None
    duplicate_proposals: bool = False


class AgentWorker:
    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self.id = config.agent_id
        self.factory = MessageFactory(self.id)
        self.conn: MessageConnection | None = None
        self.env: GridEnvironment | None = None
        self.env_version: int | None = None
        self.agent: Agent | None = None
        self.algorithm = config.algorithm
        self.registered = False
        self.peer_info: dict[str, dict] = {}
        self.position_mismatches = 0

    # ------------------------------------------------------------------ #
    def run(self) -> int:
        """Process entry point. Returns the exit code."""
        try:
            self.conn = connect(self.config.host, self.config.port)
        except OSError:
            return 1
        try:
            self._send(T.REGISTER, SERVER_ID, {"pid": os.getpid(), "algorithm": self.algorithm})
            last_rx = time.monotonic()
            while True:
                items = self.conn.receive(timeout=0.5)
                if not items:
                    if time.monotonic() - last_rx > self.config.idle_timeout:
                        return 3  # server silent for too long: exit rather than linger
                    continue
                last_rx = time.monotonic()
                for item in items:
                    if isinstance(item, ProtocolError):
                        continue  # ignore a malformed server message
                    if self.handle(item) is not None:
                        return 0
        except ConnectionClosed:
            return 0
        finally:
            self.conn.close()

    def _send(self, message_type, recipient, payload=None, **envelope):
        message = self.factory.make(message_type, recipient, payload, **envelope)
        self.conn.send(message)
        return message

    # ------------------------------------------------------------------ #
    def handle(self, m) -> str | None:
        t = m.message_type
        if t is T.REGISTER_ACK:
            self.registered = True
        elif t is T.ERROR:
            if not self.registered:
                return "exit"  # registration refused (duplicate, unknown id, ...)
        elif t is T.ENVIRONMENT_SNAPSHOT:
            self._load_snapshot(m)
        elif t is T.PLAN_REQUEST:
            self._plan(m)
        elif t is T.TICK_REQUEST:
            self._propose(m)
        elif t is T.TICK_RESULT:
            self._apply_result(m)
        elif t is T.AGENT_MESSAGE:
            self.peer_info[m.sender_id] = {"kind": m.payload["kind"], **m.payload["data"]}
            self._send(T.MESSAGE_ACK, m.sender_id, correlation_id=m.message_id)
        elif t is T.HEARTBEAT:
            self._send(T.HEARTBEAT_ACK, SERVER_ID, {"seq": m.payload["seq"]},
                       correlation_id=m.message_id)
        elif t is T.SHUTDOWN:
            return "exit"
        return None

    def _load_snapshot(self, m) -> None:
        p = m.payload
        env = GridEnvironment(p["rows"], p["cols"])
        for cell in p["obstacles"]:
            env.add_obstacle(to_position(cell))
        self.env, self.env_version = env, m.environment_version
        self.algorithm = p["algorithm"]
        goal = to_position(p["goal"]) if p["goal"] is not None else None
        self.agent = Agent(self.id, env, to_position(p["position"]), goal, self.algorithm)

    def _plan(self, m) -> None:
        if self.agent is None or m.environment_version != self.env_version or self.agent.goal is None:
            self._send(T.ERROR, SERVER_ID, {"code": "CANNOT_PLAN", "detail": "no current snapshot or goal"},
                       correlation_id=m.message_id)
            return
        result = self.agent.plan()
        self._send(T.PLAN_RESULT, SERVER_ID, {
            "found": result.found,
            "path": [list(c) for c in result.path],
            "planning_ms": round(result.time_ms, 4),
            "nodes_explored": result.nodes_explored,
        }, environment_version=self.env_version, correlation_id=m.message_id)

    def _propose(self, m) -> None:
        tick = m.tick_id
        if self.config.crash_at_tick == tick:
            os._exit(17)  # fault injection: die abruptly, no goodbye message
        if self.config.delay_at_tick == tick:
            time.sleep(self.config.delay_seconds)  # fault injection: answer late
        target = None
        if self.agent is not None and m.environment_version == self.env_version:
            nxt = self.agent.next_move()
            target = list(nxt) if nxt is not None else None
        proposal = self._send(T.MOVE_PROPOSAL, SERVER_ID, {"target": target}, tick_id=tick,
                              environment_version=m.environment_version, correlation_id=m.message_id)
        if self.config.duplicate_proposals:
            self.conn.send(proposal)  # exact duplicate (same message_id)
            self._send(T.MOVE_PROPOSAL, SERVER_ID, {"target": target}, tick_id=tick,
                       environment_version=m.environment_version, correlation_id=m.message_id)

    def _apply_result(self, m) -> None:
        if self.agent is None:
            return
        outcome = m.payload["outcome"]
        authoritative = to_position(m.payload["position"])
        if outcome == "MOVED":
            try:
                self.agent.step()  # advance the local plan only now
            except AgentError:
                pass
        elif outcome in ("REJECTED", "NO_PROPOSAL"):
            self.agent.record_wait(m.payload["reason"] or outcome)
        elif outcome == "IDLE":
            self.agent.invalidate_plan()
        if self.agent.position != authoritative:  # never trust local state over the server
            self.position_mismatches += 1
            self.agent = Agent(self.id, self.env, authoritative, self.agent.goal, self.algorithm)
        for peer in self.config.inform_peers:
            self._send(T.AGENT_MESSAGE, peer, {"kind": "status", "data": {
                "position": list(self.agent.position),
                "goal": list(self.agent.goal) if self.agent.goal else None,
                "waiting": self.agent.is_waiting, "tick": m.tick_id}})


def run_agent_worker(config: WorkerConfig) -> None:
    """Module-level target for multiprocessing (picklable under 'spawn')."""
    raise SystemExit(AgentWorker(config).run())
