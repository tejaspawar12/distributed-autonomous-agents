"""Pygame front-end for networked mode (V4): agents are separate OS processes.

This window hosts the authoritative ``SimulationServer``; every agent of the
loaded scenario runs as its own process and talks to the server over TCP on
127.0.0.1. All positions drawn are the server's committed state.

The UI never blocks on the network: each frame calls ``server.poll(0)``
(non-blocking), and ticks/planning advance through the server's phases
(``begin_tick`` -> ``tick_ready`` -> ``finish_tick``) across frames.

Reuses ``MultiAgentApp`` for the grid, agents, selection and editing; agents
cannot be added or removed here (they are processes started per scenario).
"""

from __future__ import annotations

import time

import pygame

from gridworld.agent import AgentState
from gridworld.app import ERROR, GRID_AREA, HOVER_COLOR, MUTED, OK, PANEL_BG, PANEL_WIDTH, TEXT
from gridworld.communication.process_manager import AgentProcessManager
from gridworld.communication.server import SimulationServer
from gridworld.communication.worker import WorkerConfig
from gridworld.environment import Cell, GridError, Position
from gridworld.multi_agent_evaluation import MultiScenario, scenario_independent
from gridworld.multi_app import MultiAgentApp, agent_color
from gridworld.simulation import SimulationStatus, TaskOutcome

DISCONNECTED_COLOR = (150, 150, 150)
UNRESPONSIVE_RING = (170, 60, 220)
LOG_LINES = 9


class NetworkedApp(MultiAgentApp):
    CAPTION = "Grid World — V4 Networked Agents (separate processes over TCP)"

    def __init__(self, env) -> None:
        super().__init__(env)
        self.server: SimulationServer | None = None
        self.manager: AgentProcessManager | None = None
        self.planning = False
        self._message = "Networked mode: starting agent processes..."
        self.load_scenario(scenario_independent(4))

    # ------------------------------------------------------------------ #
    # Server and processes
    # ------------------------------------------------------------------ #
    def load_scenario(self, scenario: MultiScenario) -> None:
        self.shutdown()
        super().load_scenario(scenario)  # fills self.sim from the scenario (V3 code)
        self.server = SimulationServer(self.sim, proposal_timeout=0.5,
                                       heartbeat_interval=0.5, heartbeat_timeout=2.0)
        host, port = self.server.start()
        ids = list(self.sim.agent_ids)
        self.manager = AgentProcessManager()
        self.manager.start([
            WorkerConfig(a, host, port, inform_peers=(ids[(i + 1) % len(ids)],) if len(ids) > 1 else ())
            for i, a in enumerate(ids)
        ])
        self._notify(f"Loaded {scenario.name}: {len(ids)} agent processes connecting to "
                     f"{host}:{port}. Press P to plan, Space to run.")

    def shutdown(self) -> None:
        if self.server is not None:
            self.server.stop()
            self.server = None
        if self.manager is not None:
            self.manager.stop(timeout=2.0)
            self.manager = None
        self.planning = False
        self.running = False

    def run_loop(self, screen):
        try:
            return super().run_loop(screen)
        finally:
            self.shutdown()  # never leave agent processes behind

    # ------------------------------------------------------------------ #
    # Frame update: non-blocking network work
    # ------------------------------------------------------------------ #
    def update(self, dt: float) -> None:
        server = self.server
        if server is None:
            return
        server.poll(0)
        if self.planning and server.planning_done():
            missing = server.finish_planning()
            self.planning = False
            unreachable = [a.agent_id for a in self.sim.agents if a.state is AgentState.UNREACHABLE]
            msg = f"Plans received over TCP from {len(server.last_plan_results)} agent(s)."
            if missing:
                msg += f" No reply: {', '.join(missing)}."
            if unreachable:
                msg += f" Unreachable: {', '.join(unreachable)}."
            self._notify(msg, error=bool(missing or unreachable))
            if self._start_after_plan:
                self.running = True
        if server.tick_open:
            if server.tick_ready():
                self._finish_tick()
            return
        if self.running:
            self._accumulator += dt
            if self._accumulator >= 1.0 / self.tick_rate:
                self._accumulator = 0.0
                self._apply_due_events()
                server.begin_tick()

    def _apply_due_events(self) -> None:
        """Scenario events (e.g. E's wall) go through the server: snapshot to every agent."""
        while self.pending_events and self.pending_events[0].before_tick == self.sim.tick_count:
            for cell in self.pending_events.pop(0).cells:
                try:
                    self.server.add_obstacle(cell)
                except GridError:
                    pass  # an agent's cell: skipped

    def do_tick(self) -> None:
        """Single step (N): open one networked tick; it completes in later frames."""
        if self.server is not None and not self.server.tick_open:
            self._apply_due_events()
            self.server.begin_tick()

    def _finish_tick(self) -> None:
        result = self.server.finish_tick()
        if result.invalidated:
            self.running = False
            self._notify(f"Environment changed: {len(result.invalidated)} plan(s) invalidated. "
                         "Agents have the new snapshot; press P to replan.", error=True)
        elif result.status is SimulationStatus.COMPLETED:
            self.running = False
            self._notify_outcome()
        elif result.status is SimulationStatus.STUCK:
            self.running = False
            cycles = ", ".join(" -> ".join(c + (c[0],)) for c in result.circular_waits)
            self._notify(f"Stuck at tick {self.sim.tick_count}: no agent can move."
                         + (f" Circular wait: {cycles}." if cycles else ""), error=True)
        elif result.silent:
            self._notify(f"Tick {result.tick}: no reply from {', '.join(result.silent)} before the "
                         "deadline (they stay put).", error=True)

    def unavailable_agents(self) -> tuple[str, ...]:
        """Agents whose process is disconnected: they keep their cell but cannot act."""
        if self.server is None:
            return ()
        return tuple(a for a, link in self.server.links.items() if link.status == "disconnected")

    # ------------------------------------------------------------------ #
    # Actions (override the in-process versions)
    # ------------------------------------------------------------------ #
    _start_after_plan = False

    def plan(self, only_selected: bool = False) -> bool:
        server = self.server
        if server is None or self.planning or server.tick_open:
            return False
        ids = None
        if only_selected:
            agent = self.selected_agent
            if agent is None:
                self._notify("No agent selected.", error=True)
                return False
            ids = [agent.agent_id]
        sent = server.begin_planning(ids)
        if not sent:
            self._notify("No connected agent with a goal to plan for.", error=True)
            return False
        self.planning = True
        self.running = False
        self._start_after_plan = False
        self._notify(f"PLAN_REQUEST sent to {len(sent)} agent process(es)...")
        return True

    def toggle_running(self) -> None:
        if self.running:
            self.running = False
            self._notify("Paused.")
            return
        if not any(a.has_plan for a in self.sim.agents):
            if self.plan():
                self._start_after_plan = True
            return
        self.running = True
        self._accumulator = 0.0
        self._notify(f"Running at {self.tick_rate} networked ticks/s ({self.sim.policy.value}).")

    def single_tick(self) -> None:
        self.running = False
        if not any(a.has_plan for a in self.sim.agents):
            self._notify("No active plans: press P to plan.", error=True)
            return
        self.do_tick()

    def _sync(self, ids=None) -> None:
        if self.server is not None:
            self.server.sync(ids)

    def _on_left_click(self, cell: Position) -> None:
        sim = self.sim
        occupant = sim.agent_at(cell)
        if occupant is not None:
            self.selected = occupant.agent_id
            self._notify(f"Selected {occupant.agent_id}.")
        elif self.mode.value == "Start":
            self._notify("Networked mode: agents are processes from the scenario (keys 4-9).", error=True)
        elif self.mode.value == "Goal":
            agent = self.selected_agent
            if agent is None:
                self._notify("Select an agent first.", error=True)
                return
            try:
                sim.set_goal(agent.agent_id, cell)
            except GridError as exc:
                self._notify(str(exc), error=True)
                return
            self._sync([agent.agent_id])
            self._notify(f"Goal of {agent.agent_id} set to {cell}; new snapshot sent. Press P.")
        else:
            super()._on_left_click(cell)

    def _paint(self, cell: Position) -> None:
        if cell in self.sim.reserved_cells() or self.server is None:
            return
        if self._paint_value is Cell.OBSTACLE:
            self.server.add_obstacle(cell)  # authoritative edit + snapshot to every agent
        else:
            self.server.remove_obstacle(cell)

    def _erase(self, cell: Position) -> None:
        if self.server is not None:
            self.server.remove_obstacle(cell)

    def _on_key(self, key: int) -> None:
        shift = bool(self._mods & pygame.KMOD_SHIFT)
        if key == pygame.K_m:
            self.next_mode = "single"
            self._running = False
        elif key in (pygame.K_DELETE, pygame.K_BACKSPACE, pygame.K_r):
            self._notify("Networked mode: agents are processes from the scenario (keys 4-9).", error=True)
        elif key == pygame.K_k:
            agent = self.selected_agent
            if agent is None or self.manager is None:
                self._notify("Select an agent to kill its process.", error=True)
                return
            proc = self.manager.workers[agent.agent_id].process
            if proc.is_alive():
                proc.kill()  # fault injection: the server must notice the closed connection
                self._notify(f"Killed process {proc.pid} ({agent.agent_id}). It keeps its cell.", error=True)
        elif key == pygame.K_x:
            self.running = False
            if self.server is not None and self.server.tick_open:
                return
            if shift:
                agent = self.selected_agent
                if agent is not None:
                    self._attempt(lambda: self.sim.reset_agent(agent.agent_id), f"{agent.agent_id} reset.")
                    self._sync([agent.agent_id])
            else:
                self.sim.reset()
                self._sync()
                self._notify("All agents reset; fresh snapshots sent. Press P to plan.")
        elif key in (pygame.K_g, pygame.K_c) or key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
            if self.server is not None and self.server.tick_open:
                return
            super()._on_key(key)
            self._sync()
        elif key == pygame.K_a:
            super()._on_key(key)
            if self.selected_agent is not None:
                self._sync([self.selected])  # the snapshot assigns the algorithm
        else:
            super()._on_key(key)

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def _draw_agents(self, screen: pygame.Surface) -> None:
        super()._draw_agents(screen)
        if self.server is None:
            return
        size = self.cell_size()
        radius = max(4, size // 2 - max(1, size // 8))
        for agent in self.sim.agents:
            health = self.server.health(agent.agent_id)
            center = self.cell_rect(agent.position).center
            if health in ("disconnected", "waiting"):
                pygame.draw.circle(screen, DISCONNECTED_COLOR, center, radius)
                if size >= 16:
                    label = self._label(agent.agent_id, max(12, int(size * 0.55)))
                    screen.blit(label, label.get_rect(center=center))
            elif health == "unresponsive":
                pygame.draw.circle(screen, UNRESPONSIVE_RING, center, radius + 3, 3)

    def _draw_panel(self, screen: pygame.Surface) -> None:
        x0 = GRID_AREA
        pygame.draw.rect(screen, PANEL_BG, (x0, 0, PANEL_WIDTH, GRID_AREA))
        left, right = x0 + 18, x0 + 292
        server, sim = self.server, self.sim

        def text(s: str, x: int, y: int, color=TEXT, font=None) -> None:
            screen.blit((font or self.small_font).render(s, True, color), (x, y))

        def section(title: str, rows, x: int, y: int) -> int:
            text(title, x, y, MUTED)
            y += 19
            for s, color in rows:
                text(s, x, y, color)
                y += 18
            return y + 8

        text("Grid World V4 — Networked", left, 14, font=self.font)
        if server is None:
            text("Server stopped.", left, 44, ERROR)
            return
        m, h = server.metrics, server.summary()
        summary = self.outcome()
        host, port = server.address
        y = section("SERVER (authoritative)", [
            (f"PID {server.pid}   {host}:{port}", TEXT),
            (f"Agents: {h['responsive']} ok, {h['unresponsive']} unresponsive", OK),
            (f"        {h['disconnected']} disconnected, {h['waiting']} pending",
             ERROR if h["disconnected"] else TEXT),
            (f"Messages out/in: {m.messages_sent}/{m.messages_received}", TEXT),
            (f"Bytes out/in: {m.bytes_sent:,}/{m.bytes_received:,}", TEXT),
            (f"Rejected: {sum(m.rejected.values())}   timeouts: {m.timeouts}",
             ERROR if m.rejected or m.timeouts else TEXT),
            (f"Tick {sim.tick_count}{' (collecting)' if server.tick_open else ''}   "
             f"env version {sim.env.version}", TEXT),
            (f"{summary.label()}{'  (running)' if self.running else ''}",
             OK if summary.outcome in (TaskOutcome.IN_PROGRESS, TaskOutcome.ALL_ARRIVED) else ERROR),
            (f"{sim.policy.value}   violations {sim.stats.collision_violations}", HOVER_COLOR),
            (f"Tick RTT median: {m.latency_summary('tick')[1]:.2f} ms", TEXT),
            (f"Frame draw: {self.draw_ms:.2f} ms", MUTED),
        ], left, 44)

        agent = self.selected_agent
        if agent is None:
            rows = [("None (click an agent or Tab)", MUTED)]
        else:
            link = server.links[agent.agent_id]
            health = server.health(agent.agent_id)
            hb_age = time.monotonic() - link.last_heartbeat_ack if link.last_heartbeat_ack else 0
            lat = f"{link.last_latency_ms:.2f} ms" if link.last_latency_ms is not None else "—"
            total = len(agent.path) - 1 if agent.path else 0
            done = total - len(agent.remaining_path) if total else 0
            rows = [
                (f"{agent.agent_id}  PID {link.pid or '—'}  {agent.algorithm}", agent_color(agent.agent_id)),
                (f"Connection: {health}", OK if health == "responsive" else ERROR),
                (f"Position {agent.position}  goal {agent.goal}", TEXT),
                (f"State: {agent.state.value}{' (waiting)' if agent.is_waiting else ''}  "
                 f"{done}/{total}", TEXT),
                (f"Last sent: {link.last_sent}", TEXT),
                (f"Last received: {link.last_received}", TEXT),
                (f"Last RTT: {lat}   heartbeat {hb_age:.1f}s ago", TEXT),
                (f"Waits: {agent.waiting_ticks}", TEXT),
            ]
        ry = section("SELECTED AGENT", rows, right, 14)
        if agent is not None and agent.last_blocked_reason:
            self._wrap(screen, agent.last_blocked_reason, MUTED, right, ry - 6, 250)
            ry += 30
        for k, action in (("P / Space / N", "plan / run / tick"), ("K", "kill selected process"),
                          ("1 + drag, G, C", "edit -> new snapshot"), ("3 + click", "new goal"),
                          ("S  - =", "policy  tick rate"), ("4-9", "scenario (restarts)"),
                          ("M / Esc", "single mode / quit")):
            text(k, right, ry, HOVER_COLOR)
            text(action, right + 108, ry, TEXT)
            ry += 18

        y = max(y, ry) + 6
        text("RECENT MESSAGES (newest last)", left, y, MUTED)
        y += 19
        for event in list(m.recent)[-LOG_LINES:]:
            color = ERROR if event.outcome != "ok" else (TEXT if event.direction == "in" else MUTED)
            text(event.line()[:78], left, y, color)
            y += 17

        age = pygame.time.get_ticks() / 1000 - self._message_time
        if age < 8:
            color = ERROR if self._message_is_error else OK
            self._wrap(screen, self._message, color, left, GRID_AREA - 40, PANEL_WIDTH - 36)
