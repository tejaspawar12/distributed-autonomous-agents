"""Authoritative simulation server: the V3 ``Simulation`` behind a TCP protocol.

State ownership
---------------
The server object is driven by ONE owner thread (the benchmark loop or the
Pygame loop). Only that thread changes the simulation, the agent registry or
sends messages. Network reader threads only decode bytes and enqueue events
(see transport.py). Authoritative positions change only inside
``Simulation.tick()``, called from ``finish_tick()``.

Each agent process plans its own path and sends it (PLAN_RESULT). The server
validates it against the current environment and stores it on its own copy of
that agent with V3's ``Agent.adopt_plan`` (which rejects stale versions,
starts or goals). Per tick, an agent's MOVE_PROPOSAL is accepted only if it
is exactly the next cell of the plan it declared, for the current tick and
environment version, and only once. The set of agents whose proposals arrived
in time is then handed to ``Simulation.tick(participants=...)``: conflicts are
resolved by the unchanged V3 rules in registration/policy order, so network
arrival order cannot influence who wins.

Non-blocking phases: ``begin_tick()`` sends requests; ``poll()`` processes
replies; ``tick_ready()`` says when every reply arrived or the deadline
passed; ``finish_tick()`` commits. ``run_tick()`` does all of this blocking
(for benchmarks); the UI calls the phases from its frame loop.
"""

from __future__ import annotations

import os
import queue
import time
from collections import deque
from dataclasses import dataclass, field

from gridworld.agent import AgentState
from gridworld.communication.metrics import CommMetrics
from gridworld.communication.protocol import (
    AGENT_SENDABLE,
    SERVER_ID,
    Message,
    MessageFactory,
    MessageType,
    to_position,
)
from gridworld.communication.transport import LOCALHOST, ConnectionClosed, InboundEvent, TcpServer
from gridworld.environment import Position
from gridworld.pathfinding import SearchResult, is_valid_path
from gridworld.simulation import Simulation, SimulationStatus, TickResult

T = MessageType


@dataclass
class AgentLink:
    """The server's view of one agent's connection."""

    agent_id: str
    conn_id: int | None = None
    pid: int | None = None
    status: str = "waiting"  # waiting -> connected -> disconnected (-> connected on reconnect)
    registered_at: float = 0.0
    last_received_at: float = 0.0
    last_heartbeat_ack: float = 0.0
    last_sent: str = "—"
    last_received: str = "—"
    last_latency_ms: float | None = None
    reconnects: int = 0
    disconnect_reason: str | None = None
    seen_ids: deque = field(default_factory=lambda: deque(maxlen=4096))
    seen_set: set = field(default_factory=set)

    def remember(self, message_id: str) -> bool:
        """Record a message id. False if it was already seen (duplicate)."""
        if message_id in self.seen_set:
            return False
        if len(self.seen_ids) == self.seen_ids.maxlen:
            self.seen_set.discard(self.seen_ids[0])
        self.seen_ids.append(message_id)
        self.seen_set.add(message_id)
        return True


class SimulationServer:
    def __init__(
        self,
        sim: Simulation,
        host: str = LOCALHOST,
        port: int = 0,
        proposal_timeout: float = 2.0,
        plan_timeout: float = 10.0,
        heartbeat_interval: float = 1.0,
        heartbeat_timeout: float = 3.0,
        metrics: CommMetrics | None = None,
        sync_on_register: bool = True,
    ) -> None:
        self.sim = sim
        self.transport = TcpServer(host, port)
        self.metrics = metrics or CommMetrics()
        self.proposal_timeout = proposal_timeout
        self.plan_timeout = plan_timeout
        self.heartbeat_interval = heartbeat_interval
        self.heartbeat_timeout = heartbeat_timeout
        self.sync_on_register = sync_on_register
        self.factory = MessageFactory(SERVER_ID)
        self.pid = os.getpid()
        self.links: dict[str, AgentLink] = {aid: AgentLink(aid) for aid in sim.agent_ids}
        self._conn_agent: dict[int, str] = {}  # conn id -> registered agent id
        self._closed_conns: set[int] = set()
        self.running = False
        # planning phase
        self._plan_pending: dict[str, tuple[str, float]] = {}  # agent -> (request id, sent at)
        self._plan_deadline = 0.0
        self.last_plan_results: dict[str, dict] = {}
        # tick phase
        self.tick_open = False
        self.tick_id = 0
        self._tick_deadline = 0.0
        self._tick_sent: dict[str, tuple[str, float]] = {}  # eligible agent -> (request id, sent at)
        self._proposals: dict[str, Position] = {}
        self._proposal_ids: dict[str, str] = {}  # agent -> accepted proposal message_id
        self._declined: set[str] = set()
        self.last_tick: TickResult | None = None
        self.last_finished_tick = 0
        self.timings: dict[str, float] = {"collect_s": 0.0, "resolve_s": 0.0, "results_s": 0.0}
        self.agent_messages_routed = 0
        self._hb_seq = 0
        self._hb_last = 0.0
        self._hb_sent: dict[str, float] = {}

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    @property
    def address(self) -> tuple[str, int]:
        return self.transport.address

    def start(self) -> tuple[str, int]:
        self.running = True
        self._hb_last = time.monotonic()
        return self.transport.start()

    def stop(self, reason: str = "server shutting down") -> None:
        for link in self.links.values():
            if link.status == "connected":
                self._send(link.agent_id, T.SHUTDOWN, {"reason": reason})
        self.running = False
        self.transport.stop()
        self.metrics.close()

    # ------------------------------------------------------------------ #
    # Event processing (owner thread)
    # ------------------------------------------------------------------ #
    def poll(self, timeout: float = 0.0) -> int:
        """Handle queued network events, waiting up to ``timeout`` for the first.

        Also sends heartbeats when due. Returns the number of events handled.
        """
        handled = 0
        try:
            event = self.transport.inbox.get(timeout=timeout) if timeout > 0 else \
                self.transport.inbox.get_nowait()
        except queue.Empty:
            event = None
        while event is not None:
            self._handle(event)
            handled += 1
            try:
                event = self.transport.inbox.get_nowait()
            except queue.Empty:
                event = None
        self._heartbeat()
        return handled

    def wait_until(self, condition, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while not condition():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self.poll(min(remaining, 0.05))
        return True

    def wait_for_registration(self, agent_ids=None, timeout: float = 15.0) -> bool:
        ids = list(agent_ids or self.links)
        return self.wait_until(lambda: all(self.links[a].status == "connected" for a in ids), timeout)

    def _handle(self, event: InboundEvent) -> None:
        if event.kind == "connected":
            return
        if event.kind == "closed":
            self._on_closed(event.conn_id, event.error.detail if event.error else "closed")
            return
        sender = self._conn_agent.get(event.conn_id, f"conn{event.conn_id}")
        if event.kind == "invalid":
            self.metrics.record_invalid(sender, event.size, event.error.code)
            self._send_conn(event.conn_id, T.ERROR, sender if sender in self.links else "unknown",
                            {"code": event.error.code, "detail": event.error.detail[:200]})
            return
        self.metrics.decode_s += event.decode_s
        m = event.message
        agent_id = self._conn_agent.get(event.conn_id)
        if agent_id is None:
            self._on_register(event, m)
            return
        link = self.links[agent_id]
        link.last_received_at = event.received_at
        link.last_received = m.message_type.value

        # Identity and authorization checks apply to every message.
        if m.sender_id != agent_id:
            return self._reject(event, m, "unauthorized", f"connection belongs to {agent_id}")
        if m.message_type not in AGENT_SENDABLE or m.message_type is T.REGISTER:
            return self._reject(event, m, "unauthorized", f"agents may not send {m.message_type.value}")
        if not link.remember(m.message_id):
            return self._reject(event, m, "duplicate", f"message_id {m.message_id} already received")
        if m.recipient_id != SERVER_ID and m.message_type not in (T.AGENT_MESSAGE, T.MESSAGE_ACK):
            return self._reject(event, m, "unauthorized", "only agent messages may name another agent")

        handler = {
            T.PLAN_RESULT: self._on_plan_result,
            T.MOVE_PROPOSAL: self._on_proposal,
            T.AGENT_MESSAGE: self._on_route,
            T.MESSAGE_ACK: self._on_route,
            T.HEARTBEAT_ACK: self._on_heartbeat_ack,
            T.DISCONNECT: self._on_disconnect_msg,
            T.ERROR: self._on_agent_error,
        }[m.message_type]
        handler(event, m, link)

    def _accept(self, event: InboundEvent, m: Message) -> None:
        self.metrics.record("in", m, event.size)

    def _reject(self, event: InboundEvent, m: Message, reason: str, detail: str) -> None:
        self.metrics.record("in", m, event.size, outcome="rejected", reason=reason)
        self._send_conn(event.conn_id, T.ERROR, m.sender_id,
                        {"code": reason.upper(), "detail": detail[:200]}, correlation_id=m.message_id)

    # ---- registration ------------------------------------------------------
    def _on_register(self, event: InboundEvent, m: Message) -> None:
        def refuse(reason: str, detail: str) -> None:
            self._reject(event, m, reason, detail)
            self.transport.close_connection(event.conn_id)

        if m.message_type is not T.REGISTER:
            return refuse("unregistered", "first message must be REGISTER")
        if m.recipient_id != SERVER_ID:
            return refuse("unauthorized", "REGISTER must be sent to SERVER")
        link = self.links.get(m.sender_id)
        if link is None:
            return refuse("unknown_agent", f"no agent {m.sender_id} in this simulation")
        if link.status == "connected":
            return refuse("duplicate_registration", f"{m.sender_id} is already connected")
        self._accept(event, m)
        if link.status == "disconnected":
            link.reconnects += 1  # reconnection: resync from authoritative state
        link.conn_id = event.conn_id
        link.pid = m.payload["pid"]
        link.status = "connected"
        link.disconnect_reason = None
        link.registered_at = link.last_heartbeat_ack = time.monotonic()
        link.seen_ids.clear()
        link.seen_set.clear()
        link.remember(m.message_id)
        self._conn_agent[event.conn_id] = m.sender_id
        agent = self.sim.get(m.sender_id)
        if agent.has_plan:
            agent.invalidate_plan()  # never resume from a plan made before reconnecting
        self._send(m.sender_id, T.REGISTER_ACK, {"server_pid": self.pid, "tick": self.sim.tick_count},
                   correlation_id=m.message_id)
        if self.sync_on_register:
            self.sync([m.sender_id])

    def _on_closed(self, conn_id: int, reason: str) -> None:
        if conn_id in self._closed_conns:
            return
        self._closed_conns.add(conn_id)
        agent_id = self._conn_agent.pop(conn_id, None)
        if agent_id is None:
            return
        link = self.links[agent_id]
        if link.conn_id != conn_id:
            return  # an old connection of an agent that has since reconnected
        link.status = "disconnected"
        link.conn_id = None
        link.disconnect_reason = link.disconnect_reason or reason
        agent = self.sim.get(agent_id)
        if agent.has_plan:
            agent.invalidate_plan()  # no further moves; it keeps occupying its cell
        agent.last_blocked_reason = f"disconnected ({link.disconnect_reason})"
        self._tick_sent.pop(agent_id, None)
        self._plan_pending.pop(agent_id, None)

    def _on_disconnect_msg(self, event, m, link) -> None:
        self._accept(event, m)
        link.disconnect_reason = f"agent said: {m.payload['reason']}"
        self.transport.close_connection(event.conn_id)
        self._on_closed(event.conn_id, link.disconnect_reason)

    def _on_agent_error(self, event, m, link) -> None:
        self._accept(event, m)
        self._plan_pending.pop(link.agent_id, None)

    # ---- environment synchronization ---------------------------------------
    def snapshot_payload(self, agent_id: str) -> dict:
        env, agent = self.sim.env, self.sim.get(agent_id)
        return {
            "rows": env.rows, "cols": env.cols,
            "obstacles": [list(c) for c in sorted(env.obstacles())],
            "position": list(agent.position),
            "goal": list(agent.goal) if agent.goal is not None else None,
            "algorithm": agent.algorithm,
        }

    def sync(self, agent_ids=None) -> int:
        """Send the current authoritative snapshot. Returns bytes sent."""
        sent = 0
        for aid in agent_ids or self.connected_ids():
            sent += self._send(aid, T.ENVIRONMENT_SNAPSHOT, self.snapshot_payload(aid),
                               environment_version=self.sim.env.version)
        return sent

    def add_obstacle(self, cell: Position) -> None:
        """Authoritative environment edit (agents can never edit the world)."""
        self.sim.add_obstacle(cell)  # V3 checks: never on agents, starts or goals
        self.sync()  # every agent gets the new version; old plans become stale

    def remove_obstacle(self, cell: Position) -> None:
        if self.sim.env.is_obstacle(cell):
            self.sim.remove_obstacle(cell)
            self.sync()

    # ---- planning -----------------------------------------------------------
    def begin_planning(self, agent_ids=None) -> list[str]:
        ids = [a for a in (agent_ids or self.connected_ids())
               if self.links[a].status == "connected" and self.sim.get(a).goal is not None]
        now = time.monotonic()
        for aid in ids:
            req = self._make_send(aid, T.PLAN_REQUEST, {}, environment_version=self.sim.env.version)
            if req is not None:
                self._plan_pending[aid] = (req.message_id, now)
        self._plan_deadline = now + self.plan_timeout
        return ids

    def planning_done(self) -> bool:
        return not self._plan_pending or time.monotonic() >= self._plan_deadline

    def finish_planning(self) -> list[str]:
        """Close the planning phase. Returns agents that did not answer in time."""
        missing = list(self._plan_pending)
        self.metrics.timeouts += len(missing)
        self._plan_pending.clear()
        if any(a.has_plan for a in self.sim.agents):
            self.sim.status = SimulationStatus.RUNNING
        return missing

    def plan(self, agent_ids=None) -> list[str]:
        self.begin_planning(agent_ids)
        self.wait_until(self.planning_done, self.plan_timeout + 1)
        return self.finish_planning()

    def _on_plan_result(self, event, m, link) -> None:
        aid = link.agent_id
        pending = self._plan_pending.get(aid)
        if pending is None or m.correlation_id != pending[0]:
            return self._reject(event, m, "unsolicited", "no matching PLAN_REQUEST outstanding")
        if m.environment_version != self.sim.env.version:
            self._plan_pending.pop(aid)
            return self._reject(event, m, "stale_version", "plan computed for an old environment")
        agent = self.sim.get(aid)
        path = tuple(to_position(c) for c in m.payload["path"])
        if m.payload["found"] and not is_valid_path(self.sim.env, path, agent.position, agent.goal):
            self._plan_pending.pop(aid)
            return self._reject(event, m, "bad_plan", "path is not a valid route from position to goal")
        result = SearchResult(agent.algorithm, agent.position, agent.goal,
                              path if m.payload["found"] else (),
                              float(len(path) - 1) if m.payload["found"] else float("inf"),
                              (), float(m.payload["planning_ms"]))
        if not agent.adopt_plan(result, self.sim.env.version):
            self._plan_pending.pop(aid)
            return self._reject(event, m, "stale_plan", "start, goal or version changed")
        self._accept(event, m)
        rtt = (event.received_at - pending[1]) * 1000
        self.metrics.add_latency("plan", rtt)
        link.last_latency_ms = rtt
        self.last_plan_results[aid] = {"found": m.payload["found"], "planning_ms": m.payload["planning_ms"],
                                       "nodes": m.payload["nodes_explored"], "rtt_ms": rtt}
        del self._plan_pending[aid]

    # ---- ticks --------------------------------------------------------------
    def begin_tick(self) -> list[str]:
        """Open tick ``tick_count + 1`` and send TICK_REQUESTs to eligible agents."""
        assert not self.tick_open, "previous tick not finished"
        self.tick_id = self.sim.tick_count + 1
        self.tick_open = True
        self._proposals = {}
        self._proposal_ids = {}
        self._declined = set()
        self._tick_sent = {}
        self._collect_t0 = time.perf_counter()
        now = time.monotonic()
        for aid in self.sim.agent_ids:
            agent = self.sim.get(aid)
            if self.links[aid].status == "connected" and agent.is_plan_valid():
                req = self._make_send(aid, T.TICK_REQUEST, {}, tick_id=self.tick_id,
                                      environment_version=self.sim.env.version)
                if req is not None:
                    self._tick_sent[aid] = (req.message_id, now)
        self._tick_deadline = now + self.proposal_timeout
        return list(self._tick_sent)

    def tick_ready(self) -> bool:
        outstanding = [a for a in self._tick_sent
                       if a not in self._proposals and a not in self._declined
                       and self.links[a].status == "connected"]
        return not outstanding or time.monotonic() >= self._tick_deadline

    def finish_tick(self) -> TickResult:
        """Commit the tick through the V3 engine and send TICK_RESULTs."""
        t1 = time.perf_counter()
        self.timings["collect_s"] += t1 - self._collect_t0
        participants = set(self._proposals)
        timed_out = [a for a in self._tick_sent
                     if a not in participants and a not in self._declined]
        self.metrics.timeouts += sum(self.links[a].status == "connected" for a in timed_out)
        result = self.sim.tick(participants=participants)
        t2 = time.perf_counter()
        self.timings["resolve_s"] += t2 - t1
        self.tick_open = False
        self.last_finished_tick = result.tick
        self.last_tick = result

        moved = {mv.agent_id for mv in result.moves}
        rejected = {r.agent_id: r for r in result.rejections}
        for aid in list(self._tick_sent) + list(result.invalidated):
            if self.links[aid].status != "connected":
                continue
            agent = self.sim.get(aid)
            if aid in moved:
                outcome, reason = "MOVED", None
            elif aid in rejected:
                outcome, reason = "REJECTED", agent.last_blocked_reason
            elif aid in result.invalidated:
                outcome, reason = "IDLE", "plan invalidated: environment changed"
            elif aid in self._declined:
                outcome, reason = "IDLE", "agent proposed no move"
            else:
                outcome, reason = "NO_PROPOSAL", "no valid proposal before the deadline"
            # Correlate with the proposal it answers (or the tick request), so one
            # movement can be traced end to end: TICK_REQUEST -> MOVE_PROPOSAL -> TICK_RESULT.
            answers = self._proposal_ids.get(aid) or (self._tick_sent.get(aid) or (None,))[0]
            self._send(aid, T.TICK_RESULT, {"outcome": outcome, "position": list(agent.position),
                                            "reason": reason, "state": agent.state.value},
                       tick_id=result.tick, environment_version=self.sim.env.version,
                       correlation_id=answers)
        self.timings["results_s"] += time.perf_counter() - t2
        return result

    def run_tick(self) -> TickResult:
        self.begin_tick()
        self.wait_until(self.tick_ready, self.proposal_timeout + 1)
        return self.finish_tick()

    def _on_proposal(self, event, m, link) -> None:
        aid = link.agent_id
        if not self.tick_open or m.tick_id != self.tick_id:
            reason = "late" if m.tick_id is not None and m.tick_id <= self.last_finished_tick else "stale_tick"
            return self._reject(event, m, reason, f"tick {m.tick_id} is not the open tick")
        if m.environment_version != self.sim.env.version:
            return self._reject(event, m, "stale_version", "environment version changed")
        if aid not in self._tick_sent:
            return self._reject(event, m, "not_eligible", "agent has no valid plan this tick")
        if aid in self._proposals or aid in self._declined:
            return self._reject(event, m, "duplicate", "already proposed for this tick")
        target = m.payload["target"]
        if target is None:
            self._accept(event, m)
            self._declined.add(aid)
            return
        expected = self.sim.get(aid).next_move()
        if expected is None or to_position(target) != expected:
            return self._reject(event, m, "plan_mismatch", "proposal is not the next cell of the declared plan")
        self._accept(event, m)
        self._proposals[aid] = expected
        self._proposal_ids[aid] = m.message_id
        rtt = (event.received_at - self._tick_sent[aid][1]) * 1000
        self.metrics.add_latency("tick", rtt)
        link.last_latency_ms = rtt

    # ---- agent-to-agent routing ---------------------------------------------
    def _on_route(self, event, m, link) -> None:
        target = self.links.get(m.recipient_id)
        if target is None or m.recipient_id == m.sender_id:
            return self._reject(event, m, "unknown_recipient", f"{m.recipient_id} is not a valid recipient")
        if target.status != "connected":
            # A known agent that is disconnected (or has not connected yet).
            return self._reject(event, m, "recipient_unavailable",
                                f"{m.recipient_id} is {target.status}")
        self._accept(event, m)
        self.agent_messages_routed += 1
        self._forward(m.recipient_id, m)

    # ---- heartbeats ---------------------------------------------------------
    def _heartbeat(self) -> None:
        now = time.monotonic()
        if not self.running or now - self._hb_last < self.heartbeat_interval:
            return
        self._hb_last = now
        self._hb_seq += 1
        for aid in self.connected_ids():
            self._make_send(aid, T.HEARTBEAT, {"seq": self._hb_seq})
            self._hb_sent.setdefault(aid, now)

    def _on_heartbeat_ack(self, event, m, link) -> None:
        self._accept(event, m)
        link.last_heartbeat_ack = event.received_at
        sent = self._hb_sent.pop(link.agent_id, None)
        if sent is not None:
            self.metrics.add_latency("heartbeat", (event.received_at - sent) * 1000)

    def health(self, agent_id: str) -> str:
        """responsive / unresponsive / disconnected / waiting.

        'unresponsive' means no heartbeat reply for ``heartbeat_timeout``
        seconds. That is evidence, not proof: the process may be alive but
        busy, or its replies delayed.
        """
        link = self.links[agent_id]
        if link.status != "connected":
            return link.status
        if time.monotonic() - link.last_heartbeat_ack > self.heartbeat_timeout:
            return "unresponsive"
        return "responsive"

    # ------------------------------------------------------------------ #
    # Sending
    # ------------------------------------------------------------------ #
    def connected_ids(self) -> list[str]:
        return [aid for aid, link in self.links.items() if link.status == "connected"]

    def _make_send(self, agent_id: str, message_type, payload, **envelope) -> Message | None:
        m = self.factory.make(message_type, agent_id, payload, **envelope)
        return m if self._transmit(agent_id, m) else None

    def _send(self, agent_id: str, message_type, payload, **envelope) -> int:
        m = self.factory.make(message_type, agent_id, payload, **envelope)
        return self._transmit(agent_id, m)

    def _forward(self, agent_id: str, m: Message) -> int:
        return self._transmit(agent_id, m)

    def _transmit(self, agent_id: str, m: Message) -> int:
        link = self.links[agent_id]
        if link.conn_id is None:
            return 0
        try:
            size, encode_s = self.transport.send(link.conn_id, m)
        except ConnectionClosed as exc:
            self._on_closed(link.conn_id, f"send failed: {exc}")
            return 0
        self.metrics.encode_s += encode_s
        self.metrics.record("out", m, size)
        link.last_sent = m.message_type.value
        return size

    def _send_conn(self, conn_id: int, message_type, recipient: str, payload, **envelope) -> None:
        m = self.factory.make(message_type, recipient if recipient in self.links else "unknown",
                              payload, **envelope)
        try:
            size, _ = self.transport.send(conn_id, m)
            self.metrics.record("out", m, size)
        except ConnectionClosed:
            pass

    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        health = [self.health(a) for a in self.links]
        return {
            "connected": health.count("responsive") + health.count("unresponsive"),
            "responsive": health.count("responsive"),
            "unresponsive": health.count("unresponsive"),
            "disconnected": health.count("disconnected"),
            "waiting": health.count("waiting"),
        }

    def arrived(self) -> int:
        return sum(a.state is AgentState.ARRIVED for a in self.sim.agents)
