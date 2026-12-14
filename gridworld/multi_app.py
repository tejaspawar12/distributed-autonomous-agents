"""Pygame front-end for multi-agent mode (V3).

Reuses the V2 editor (``GridWorldApp``) for geometry, drag-painting, edit
modes, messages and the main loop; replaces navigation, drawing and the side
panel. Every rule lives in ``Simulation``: this class only forwards input to
it and draws its state. Simulation ticks are driven by elapsed time at a
configurable tick rate, independent of the frame rate.

Every key is handled here; only an explicit allowlist of V1 editing keys is
passed to the base class, so no single-agent action can fire in this mode.
"""

from __future__ import annotations

import statistics

import pygame

from gridworld.agent import AgentState
from gridworld.app import (
    BG, ERROR, FREE_COLOR, GRID_AREA, GRID_LINE, HOVER_COLOR, MUTED, OBSTACLE_COLOR,
    OK, PANEL_BG, PANEL_WIDTH, TEXT, EditMode, GridWorldApp,
)
from gridworld.environment import Cell, GridEnvironment, GridError, Position
from gridworld.multi_agent_evaluation import (
    MultiScenario, scenario_dynamic_obstacle, scenario_head_on, scenario_independent,
    scenario_intersection, scenario_one_way_bottleneck, scenario_random,
)
from gridworld.pathfinding import ALGORITHMS
from gridworld.scheduling import SchedulingPolicy
from gridworld.simulation import (
    Simulation, SimulationError, SimulationStatus, TaskOutcome, summarize_outcome,
)

TICK_RATES = (1, 2, 4, 8, 15, 30, 60)  # simulation ticks per second
MAX_TICKS_PER_FRAME = 10  # keeps the UI responsive if a frame is slow
PALETTE = [
    (230, 25, 75), (60, 160, 70), (0, 110, 200), (245, 130, 48), (145, 30, 180),
    (0, 150, 150), (220, 40, 200), (120, 120, 0), (0, 0, 140), (150, 90, 30),
    (128, 0, 0), (80, 80, 80),
]
WAIT_RING = (255, 160, 0)
PROLONGED_RING = (230, 0, 0)
ARRIVED_RING = (40, 200, 90)
SELECT_RING = (255, 215, 0)
V1_KEYS = {  # handled by the base editor unchanged
    pygame.K_ESCAPE, pygame.K_q, pygame.K_1, pygame.K_2, pygame.K_3,
    pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET,
}


def agent_color(agent_id: str) -> tuple[int, int, int]:
    digits = "".join(ch for ch in agent_id if ch.isdigit())
    index = int(digits) - 1 if digits else sum(map(ord, agent_id))
    return PALETTE[index % len(PALETTE)]


class MultiAgentApp(GridWorldApp):
    CAPTION = "Grid World — V3 Multi-Agent Simulation"

    def __init__(self, env: GridEnvironment) -> None:
        super().__init__(env)
        self.sim = Simulation(env)
        self.selected: str | None = None
        self.running = False  # auto-ticking (False = paused)
        self.rate_index = 3
        self.show_all_paths = True
        self.pending_events: list = []
        self.random_seed = 1
        self._mods = 0
        self._accumulator = 0.0
        self._labels: dict[tuple[str, int], pygame.Surface] = {}
        self._message = "Multi-agent mode. Press 4-9 for a scenario, or 2 + click to add agents."

    @property
    def tick_rate(self) -> int:
        return TICK_RATES[self.rate_index]

    @property
    def selected_agent(self):
        if self.selected is not None and self.selected in self.sim.agent_ids:
            return self.sim.get(self.selected)
        self.selected = None
        return None

    # ------------------------------------------------------------------ #
    # Loop hooks
    # ------------------------------------------------------------------ #
    def sync_agent(self) -> None:
        """No single agent here; the simulation validates state every tick."""

    def update(self, dt: float) -> None:
        if not self.running:
            return
        self._accumulator += dt
        interval = 1.0 / self.tick_rate
        ticks = 0
        while self._accumulator >= interval and self.running:
            self._accumulator -= interval
            self.do_tick()
            ticks += 1
            if ticks >= MAX_TICKS_PER_FRAME:
                self._accumulator = 0.0  # drop the backlog rather than freeze
                break

    def do_tick(self) -> None:
        """One simulation tick, plus scheduled scenario events and UI feedback."""
        while self.pending_events and self.pending_events[0].before_tick == self.sim.tick_count:
            for cell in self.pending_events.pop(0).cells:
                try:
                    self.sim.add_obstacle(cell)
                except GridError:
                    pass  # an agent stands there; skip that cell
        try:
            result = self.sim.tick()
        except SimulationError as exc:
            self.running = False
            self._notify(f"Simulation error: {exc}", error=True)
            return
        if result.invalidated:
            self.running = False
            self._notify(f"Environment changed: {len(result.invalidated)} plan(s) invalidated, "
                         "simulation paused. Press P to replan.", error=True)
        elif result.status is SimulationStatus.COMPLETED:
            self.running = False
            self._notify_outcome()
        elif result.status is SimulationStatus.STUCK:
            self.running = False
            cycles = ", ".join(" -> ".join(cyc + (cyc[0],)) for cyc in result.circular_waits)
            detail = f" Circular wait: {cycles}." if cycles else " Blocked by stationary agents."
            self._notify(f"Stuck at tick {self.sim.tick_count}: no agent can move.{detail}",
                         error=True)

    def unavailable_agents(self) -> tuple[str, ...]:
        """Agents that cannot act (none in-process; networked mode overrides)."""
        return ()

    def outcome(self):
        return summarize_outcome(self.sim, self.unavailable_agents())

    def _notify_outcome(self) -> None:
        """Report the end of a run without calling an incomplete run 'completed'."""
        summary = self.outcome()
        tick = self.sim.tick_count
        if summary.success:
            self._notify(f"All {summary.total} agents arrived at tick {tick}.")
        elif summary.outcome is TaskOutcome.AWAITING_PLAN:
            self._notify(f"Tick {tick}: agents waiting for a plan: "
                         f"{', '.join(summary.awaiting_plan)}. Press P.", error=True)
        else:
            self._notify(f"Finished incomplete at tick {tick}: {len(summary.arrived)}/"
                         f"{summary.total} arrived. Not arrived: {summary.not_arrived_detail()}.",
                         error=True)

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #
    def plan(self, only_selected: bool = False) -> bool:
        sim = self.sim
        if only_selected:
            agent = self.selected_agent
            if agent is None:
                self._notify("No agent selected (Tab or click an agent).", error=True)
                return False
            if agent.goal is None:
                self._notify(f"{agent.agent_id} has no goal: press 3, then click a cell.", error=True)
                return False
            ids = [agent.agent_id]
        else:
            ids = None
        if not sim.agents:
            self._notify("No agents: press 2 and click cells, or load a scenario (4-9).", error=True)
            return False
        self.running = False
        results = sim.plan(ids)
        if not results:
            self._notify("No agent has a goal yet: select one, press 3, click a cell.", error=True)
            return False
        missing = [a.agent_id for a in sim.agents if a.goal is None]
        unreachable = [aid for aid, r in results.items() if not r.found]
        total_ms = sum(r.time_ms for r in results.values())
        msg = f"Planned {len(results)} agent(s) in {total_ms:.2f} ms."
        if unreachable:
            msg += f" Unreachable: {', '.join(unreachable)}."
        if missing:
            msg += f" No goal: {', '.join(missing)}."
        self._notify(msg, error=bool(unreachable or missing))
        return any(a.has_plan for a in sim.agents)

    def toggle_running(self) -> None:
        if self.running:
            self.running = False
            self._notify("Paused.")
            return
        if not any(a.has_plan for a in self.sim.agents) and not self.plan():
            return
        self.running = True
        self._accumulator = 0.0
        self._notify(f"Running at {self.tick_rate} ticks/s ({self.sim.policy.value}).")

    def single_tick(self) -> None:
        self.running = False
        if not any(a.has_plan for a in self.sim.agents):
            self._notify("No active plans: press P to plan.", error=True)
            return
        self.do_tick()

    def load_scenario(self, scenario: MultiScenario) -> None:
        env, sim = self.env, self.sim
        self.running = False
        sim.clear()
        env.clear_start()  # single-agent start/goal are not used in this mode
        env.clear_goal()
        env.clear_obstacles()
        env.resize(scenario.rows, scenario.cols)
        for cell in scenario.obstacles:
            env.add_obstacle(cell)
        for spec in scenario.agents:
            sim.add_agent(spec.start, spec.goal, spec.algorithm)
        self.pending_events = sorted(scenario.events, key=lambda e: e.before_tick)
        self.selected = sim.agent_ids[0] if sim.agents else None
        self.hover = None
        self._notify(f"Loaded {scenario.name}: {scenario.purpose}. Press Space to run.")

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #
    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN:
            self._mods = getattr(event, "mod", 0)
        super().handle_event(event)

    def _on_left_click(self, cell: Position) -> None:
        sim = self.sim
        occupant = sim.agent_at(cell)
        if occupant is not None:
            self.selected = occupant.agent_id
            self._notify(f"Selected {occupant.agent_id}.")
            return
        if self.mode is EditMode.OBSTACLE:
            if cell in sim.reserved_cells():
                self._notify("Cell reserved by an agent's position, start or goal.", error=True)
                return
            self._paint_value = Cell.FREE if self.env.is_obstacle(cell) else Cell.OBSTACLE
            self._paint(cell)
        elif self.mode is EditMode.START:
            try:
                agent = sim.add_agent(cell, algorithm=self.algorithm)
            except GridError as exc:
                self._notify(str(exc), error=True)
                return
            self.selected = agent.agent_id
            self._notify(f"Created {agent.agent_id} at {cell}. Press 3 and click its goal.")
        else:
            agent = self.selected_agent
            if agent is None:
                self._notify("Select an agent first (click it or press Tab).", error=True)
                return
            try:
                sim.set_goal(agent.agent_id, cell)
            except GridError as exc:
                self._notify(str(exc), error=True)
                return
            self._notify(f"Goal of {agent.agent_id} set to {cell}.")

    def _paint(self, cell: Position) -> None:
        if cell in self.sim.reserved_cells():
            return
        if self._paint_value is Cell.OBSTACLE:
            self.sim.add_obstacle(cell)
        else:
            self.sim.remove_obstacle(cell)

    def _erase(self, cell: Position) -> None:
        self.sim.remove_obstacle(cell)

    def _on_key(self, key: int) -> None:
        sim = self.sim
        shift = bool(self._mods & pygame.KMOD_SHIFT)
        scenarios = {
            pygame.K_4: scenario_independent,
            pygame.K_5: scenario_intersection,
            pygame.K_6: scenario_head_on,
            pygame.K_7: scenario_one_way_bottleneck,
            pygame.K_8: scenario_dynamic_obstacle,
        }
        if key in V1_KEYS:
            super()._on_key(key)
        elif key == pygame.K_m:
            self.next_mode = "networked"
            self._running = False
        elif key in scenarios:
            self.load_scenario(scenarios[key]())
        elif key == pygame.K_9:
            self.load_scenario(scenario_random(20, 40, seed=self.random_seed))
            self.random_seed += 1
        elif key == pygame.K_g:
            n = sim.generate_random_obstacles(self.density)
            self._notify(f"Generated {n} random obstacles (agent cells kept free).")
        elif key == pygame.K_c:
            sim.clear_obstacles()
            self._notify("Obstacles cleared.")
        elif key == pygame.K_r:
            self.running = False
            sim.clear()
            self.pending_events = []
            self.env.clear_obstacles()
            self._notify("Removed all agents and obstacles.")
        elif key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
            d_rows = {pygame.K_UP: 1, pygame.K_DOWN: -1}.get(key, 0)
            d_cols = {pygame.K_RIGHT: 1, pygame.K_LEFT: -1}.get(key, 0)
            rows, cols = self.env.rows + d_rows, self.env.cols + d_cols
            self._attempt(lambda: sim.resize(rows, cols), f"Resized to {rows} x {cols}.")
            self.hover = None
        elif key == pygame.K_TAB:
            ids = list(sim.agent_ids)
            if ids:
                i = ids.index(self.selected) + 1 if self.selected in ids else 0
                self.selected = ids[i % len(ids)]
                self._notify(f"Selected {self.selected}.")
        elif key in (pygame.K_DELETE, pygame.K_BACKSPACE):
            agent = self.selected_agent
            if agent is None:
                self._notify("No agent selected.", error=True)
            else:
                sim.remove_agent(agent.agent_id)
                self._notify(f"Removed {agent.agent_id}.")
                self.selected = sim.agent_ids[0] if sim.agents else None
        elif key == pygame.K_a:
            names = list(ALGORITHMS)
            self.algorithm = names[(names.index(self.algorithm) + 1) % len(names)]
            agent = self.selected_agent
            if agent is not None:
                sim.set_algorithm(agent.agent_id, self.algorithm)
                self._notify(f"{agent.agent_id} algorithm: {self.algorithm} (press Shift+P to replan it).")
            else:
                self._notify(f"Algorithm for new agents: {self.algorithm}.")
        elif key == pygame.K_p:
            self.plan(only_selected=shift)
        elif key == pygame.K_SPACE:
            self.toggle_running()
        elif key == pygame.K_n:
            self.single_tick()
        elif key == pygame.K_x:
            self.running = False
            if shift:
                agent = self.selected_agent
                if agent is not None:
                    self._attempt(lambda: sim.reset_agent(agent.agent_id),
                                  f"{agent.agent_id} reset to its start.")
            else:
                sim.reset()
                self._notify("Simulation reset: all agents back at their starts.")
        elif key == pygame.K_s:
            policies = list(SchedulingPolicy)
            sim.policy = policies[(policies.index(sim.policy) + 1) % len(policies)]
            self._notify(f"Scheduling policy: {sim.policy.value}.")
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.rate_index = max(0, self.rate_index - 1)
            self._notify(f"Tick rate: {self.tick_rate}/s")
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.rate_index = min(len(TICK_RATES) - 1, self.rate_index + 1)
            self._notify(f"Tick rate: {self.tick_rate}/s")
        elif key == pygame.K_v:
            self.show_all_paths = not self.show_all_paths
            self._notify("Showing all paths." if self.show_all_paths else "Showing selected path only.")

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def draw(self, screen: pygame.Surface) -> None:
        screen.fill(BG)
        screen.blit(self._cells_surface(), (0, 0))
        self._draw_agents(screen)
        if self.hover is not None:
            pygame.draw.rect(screen, HOVER_COLOR, self.cell_rect(self.hover), 2)
        self._draw_panel(screen)

    def _cells_surface(self) -> pygame.Surface:
        env = self.env
        key = ("multi", env.version, env.rows, env.cols)
        if self._grid_cache is not None and self._grid_cache_key == key:
            return self._grid_cache
        surface = pygame.Surface((GRID_AREA, GRID_AREA))
        surface.fill(BG)
        lines = self.cell_size() >= 6
        for r in range(env.rows):
            for c in range(env.cols):
                rect = self.cell_rect((r, c))
                pygame.draw.rect(surface, OBSTACLE_COLOR if env.is_obstacle((r, c)) else FREE_COLOR, rect)
                if lines:
                    pygame.draw.rect(surface, GRID_LINE, rect, 1)
        self._grid_cache, self._grid_cache_key = surface, key
        return surface

    def _label(self, text: str, size: int) -> pygame.Surface:
        key = (text, size)
        if key not in self._labels:
            self._labels[key] = pygame.font.Font(None, size).render(text, True, (255, 255, 255))
        return self._labels[key]

    def _draw_agents(self, screen: pygame.Surface) -> None:
        size = self.cell_size()
        agents = self.sim.agents
        selected = self.selected_agent

        # Paths (remaining part), then goals, so agents are drawn on top.
        for agent in agents:
            if agent.has_plan and (self.show_all_paths or agent is selected):
                pts = [self.cell_rect(agent.position).center] + \
                      [self.cell_rect(c).center for c in agent.remaining_path]
                if len(pts) > 1:
                    width = max(2, size // 6) if agent is selected else max(1, size // 10)
                    pygame.draw.lines(screen, agent_color(agent.agent_id), False, pts, width)
        for agent in agents:
            if agent.goal is not None:
                rect = self.cell_rect(agent.goal).inflate(-max(2, size // 5), -max(2, size // 5))
                pygame.draw.rect(screen, agent_color(agent.agent_id), rect, max(2, size // 8))

        # Blocked movements from the last tick: red stub toward the refused cell.
        last = self.sim.last_tick
        if last is not None:
            for rej in last.rejections:
                a = self.cell_rect(rej.source).center
                b = self.cell_rect(rej.target).center
                mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
                pygame.draw.line(screen, PROLONGED_RING, a, mid, max(2, size // 8))

        radius = max(4, size // 2 - max(1, size // 8))
        label_size = max(12, int(size * 0.55))
        for agent in agents:
            center = self.cell_rect(agent.position).center
            ring = None
            if agent.state is AgentState.ARRIVED:
                ring = ARRIVED_RING
            elif agent.has_plan and agent.consecutive_waits >= self.sim.block_threshold:
                ring = PROLONGED_RING
            elif agent.is_waiting:
                ring = WAIT_RING
            if agent is selected:
                pygame.draw.circle(screen, SELECT_RING, center, radius + 5)
            pygame.draw.circle(screen, ring or (255, 255, 255), center, radius + 2)
            pygame.draw.circle(screen, agent_color(agent.agent_id), center, radius)
            if agent.state is AgentState.UNREACHABLE:
                d = radius
                pygame.draw.line(screen, ERROR, (center[0] - d, center[1] - d), (center[0] + d, center[1] + d), 3)
                pygame.draw.line(screen, ERROR, (center[0] - d, center[1] + d), (center[0] + d, center[1] - d), 3)
            if size >= 16:
                label = self._label(agent.agent_id, label_size)
                screen.blit(label, label.get_rect(center=center))

    def _draw_panel(self, screen: pygame.Surface) -> None:
        x0 = GRID_AREA
        pygame.draw.rect(screen, PANEL_BG, (x0, 0, PANEL_WIDTH, GRID_AREA))
        left, right = x0 + 18, x0 + 292
        sim = self.sim

        def text(s: str, x: int, y: int, color=TEXT, font=None) -> None:
            screen.blit((font or self.small_font).render(s, True, color), (x, y))

        def section(title: str, rows: list[tuple[str, tuple]], x: int, y: int) -> int:
            text(title, x, y, MUTED)
            y += 19
            for s, color in rows:
                text(s, x, y, color)
                y += 19
            return y + 8

        # ---- Left column: simulation and selected agent
        text("Grid World V3 — Multi-Agent", left, 14, font=self.font)
        c = sim.counts()
        s = sim.stats
        durations = s.tick_durations_ms[-200:]
        med = statistics.median(durations) if durations else 0.0
        summary = self.outcome()
        status = summary.label() if sim.tick_count or c["active"] else "Ready"
        cycles = len(sim.last_tick.circular_waits) if sim.last_tick else 0
        status_color = OK if summary.outcome in (TaskOutcome.IN_PROGRESS, TaskOutcome.ALL_ARRIVED) \
            else ERROR
        y = section("SIMULATION", [
            (f"{status}{'  (running)' if self.running else ''}", status_color),
            (f"Tick: {sim.tick_count}    Rate: {self.tick_rate}/s", TEXT),
            (f"Policy: {sim.policy.value}", HOVER_COLOR),
            (f"Agents: {c['total']}  active {c['active']}  arrived {c['arrived']}", TEXT),
            (f"Moving {c['moving']}  waiting {c['waiting']}  unreachable {c['unreachable']}", TEXT),
            (f"Prolonged: {c['prolonged']}   circular waits: {cycles}", TEXT),
            (f"Conflicts V/E/O/F: {s.vertex_conflicts}/{s.edge_conflicts}/"
             f"{s.occupied_conflicts}/{s.following_conflicts}", TEXT),
            (f"Rejected moves: {s.rejected_proposals}   Moves: {s.moves}", TEXT),
            (f"Collision violations: {s.collision_violations}",
             OK if s.collision_violations == 0 else ERROR),
            (f"Sim tick: {med:.3f} ms (median)", TEXT),
            (f"Frame draw: {self.draw_ms:.2f} ms", MUTED),
            (f"Grid {self.env.rows}x{self.env.cols}  edit: {self.mode.value}", MUTED),
        ], left, 44)

        agent = self.selected_agent
        if agent is None:
            rows = [("None (click an agent or press Tab)", MUTED)]
        else:
            total = len(agent.path) - 1 if agent.path else 0
            done = total - len(agent.remaining_path) if total else 0
            state = agent.state.value + ("  (waiting)" if agent.is_waiting else "")
            rows = [
                (f"{agent.agent_id}   algorithm {agent.algorithm}", agent_color(agent.agent_id)),
                (f"Position {agent.position}  goal {agent.goal or '—'}", TEXT),
                (f"State: {state}", ERROR if agent.state is AgentState.UNREACHABLE else OK),
                (f"Path progress: {done}/{total}   steps {agent.steps_taken}", TEXT),
                (f"Waiting ticks: {agent.waiting_ticks} (streak {agent.consecutive_waits})", TEXT),
            ]
        y = section("SELECTED AGENT", rows, left, y)
        if agent is not None and agent.last_blocked_reason:
            text("Last block:", left, y - 8, MUTED)
            self._wrap(screen, agent.last_blocked_reason, MUTED, left, y + 10, 262)

        # ---- Right column: controls
        ry = 14
        for title, keys in (
            ("EDITING", (
                ("1 / 2 / 3", "obstacle/agent/goal"),
                ("Click agent", "select (Tab: next)"),
                ("Delete", "remove selected"),
                ("G / C / R", "random/clear/all"),
                ("[ ]  arrows", "density / size"),
            )),
            ("SIMULATION", (
                ("P / Shift+P", "plan all / selected"),
                ("A", "cycle algorithm"),
                ("Space / N", "run-pause / 1 tick"),
                ("X / Shift+X", "reset all / selected"),
                ("S", "scheduling policy"),
                ("- / =", "tick rate"),
                ("V", "all paths / selected"),
            )),
            ("SCENARIOS", (
                ("4 / 5 / 6", "open/cross/head-on"),
                ("7 / 8 / 9", "queue/wall/random"),
                ("M / Esc", "networked / quit"),
            )),
        ):
            text(title, right, ry, MUTED)
            ry += 19
            for k, action in keys:
                text(k, right, ry, HOVER_COLOR)
                text(action, right + 98, ry, TEXT)
                ry += 18
            ry += 8

        # ---- Legend
        text("LEGEND", right, ry, MUTED)
        ry += 19
        for color, label in ((WAIT_RING, "waiting"), (PROLONGED_RING, "prolonged block / refused move"),
                             (ARRIVED_RING, "arrived"), (SELECT_RING, "selected")):
            pygame.draw.circle(screen, color, (right + 7, ry + 7), 6, 3)
            text(label, right + 20, ry, TEXT)
            ry += 18
        text("square = goal, line = path", right, ry, TEXT)

        # ---- Status message
        age = pygame.time.get_ticks() / 1000 - self._message_time
        if age < 8:
            color = ERROR if self._message_is_error else OK
            self._wrap(screen, self._message, color, left, GRID_AREA - 58, PANEL_WIDTH - 36)

    def _wrap(self, screen, message: str, color, x: int, y: int, width: int) -> None:
        words, line = message.split(), ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if self.small_font.size(candidate)[0] > width and line:
                screen.blit(self.small_font.render(line, True, color), (x, y))
                y += 18
                line = word
            else:
                line = candidate
        if line:
            screen.blit(self.small_font.render(line, True, color), (x, y))
