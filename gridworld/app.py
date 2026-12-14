"""Pygame front-end: environment editor (V1) + single-agent navigation (V2).

Responsibilities are deliberately narrow:
  * translate mouse/keyboard input into calls on ``GridEnvironment``/``Agent``
  * advance the agent on a timer while navigation is running
  * draw the environment, search overlay, agent and side panel

All rules live in the environment, agent and pathfinding modules. This module
only catches their exceptions and shows them. Everything runs on the main
thread: planning is fast enough (milliseconds) that no concurrency is needed.
"""

from __future__ import annotations

import math
import time
from enum import Enum

import pygame

from gridworld.agent import Agent, AgentState
from gridworld.environment import Cell, GridEnvironment, GridError, Position
from gridworld.evaluation import compare_algorithms
from gridworld.pathfinding import ALGORITHMS, SearchResult

# --- Layout -----------------------------------------------------------------
GRID_AREA = 720  # square drawing area for the grid, in pixels
PANEL_WIDTH = 560
WINDOW_SIZE = (GRID_AREA + PANEL_WIDTH, GRID_AREA)
FPS = 60

# --- Colours (RGB) ----------------------------------------------------------
BG = (24, 26, 31)
PANEL_BG = (34, 37, 44)
FREE_COLOR = (236, 239, 244)
OBSTACLE_COLOR = (52, 58, 70)
GRID_LINE = (200, 205, 214)
START_COLOR = (46, 160, 67)
GOAL_COLOR = (215, 58, 73)
HOVER_COLOR = (255, 200, 60)
EXPLORED_COLOR = (186, 214, 245)
PATH_COLOR = (250, 190, 90)
AGENT_COLOR = (40, 100, 220)
TEXT = (230, 232, 236)
MUTED = (150, 156, 168)
ERROR = (255, 110, 110)
OK = (120, 210, 140)

DENSITY_STEP = 0.05
MESSAGE_SECONDS = 5.0
SPEEDS = (1, 2, 4, 8, 15, 30, 60)  # agent moves per second
COMPARISON_REPEATS = 3  # timed runs per algorithm for the comparison panel


class EditMode(Enum):
    """What a left click does."""

    OBSTACLE = "Obstacle"
    START = "Start"
    GOAL = "Goal"


class GridWorldApp:
    """Interactive editor and navigation viewer for a ``GridEnvironment``."""

    def __init__(self, env: GridEnvironment) -> None:
        self.env = env
        # --- V1 editor state
        self.mode = EditMode.OBSTACLE
        self.density = 0.25
        self.hover: Position | None = None
        # While dragging in obstacle mode we paint or erase consistently,
        # decided by the first cell clicked (None = not dragging).
        self._paint_value: Cell | None = None
        self._message = "Ready."
        self._message_is_error = False
        self._message_time = 0.0
        self._running = True
        self.next_mode: str | None = None  # set to "multi" to switch modes (V3)
        # --- V2 navigation state
        self.algorithm = "A*"
        self.agent: Agent | None = None
        self.result: SearchResult | None = None  # search shown on the grid
        self._result_env_version = -1  # env.version the shown result was computed on
        self.comparison: list[tuple[SearchResult, float]] = []
        self.navigating = False  # auto-stepping on a timer (False = paused)
        self.speed_index = 3
        self.show_explored = True
        self._step_accumulator = 0.0
        self.draw_ms = 0.0  # smoothed time to draw one frame
        # Cached grid surface, rebuilt only when what it shows changes.
        self._grid_cache: pygame.Surface | None = None
        self._grid_cache_key: tuple | None = None
        self._overlay_version = 0

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    CAPTION = "Grid World — V2 Single Autonomous Agent"

    def run(self) -> None:
        """Standalone entry point (V2 behaviour): open a window and run this mode."""
        pygame.init()
        screen = pygame.display.set_mode(WINDOW_SIZE)
        try:
            self.run_loop(screen)
        finally:
            pygame.quit()

    def run_loop(self, screen: pygame.Surface) -> str | None:
        """Run until quit or mode switch. Returns the next mode name or None."""
        pygame.display.set_caption(self.CAPTION)
        clock = pygame.time.Clock()
        self.init_fonts()
        while self._running:
            dt = clock.tick(FPS) / 1000
            for event in pygame.event.get():
                self.handle_event(event)
            self.sync_agent()  # after edits, before any movement
            self.update(dt)
            t0 = time.perf_counter()
            self.draw(screen)
            self.draw_ms = 0.9 * self.draw_ms + 0.1 * (time.perf_counter() - t0) * 1000
            pygame.display.flip()
        return self.next_mode

    def init_fonts(self) -> None:
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 20)
        self.title_font = pygame.font.Font(None, 32)

    @property
    def speed(self) -> int:
        return SPEEDS[self.speed_index]

    # ------------------------------------------------------------------ #
    # Agent lifecycle and safety
    # ------------------------------------------------------------------ #
    def sync_agent(self) -> None:
        """Keep the agent consistent with the (possibly just edited) environment.

        * no start -> no agent
        * start moved, or the agent's cell became invalid -> fresh agent at start
        * plan made against an older environment -> drop it and stop navigating
        """
        env = self.env
        agent = self.agent
        if env.start is None:
            if agent is not None:
                self.agent = None
                self._set_result(None)
                self.navigating = False
            return
        if (
            agent is None
            or agent.start != env.start
            or not env.in_bounds(agent.position)
            or env.is_obstacle(agent.position)
        ):
            self.agent = Agent("agent-1", env, env.start)
            self._set_result(None)
            self.navigating = False
            return
        plan_stale = agent.has_plan and not agent.is_plan_valid()
        result_stale = self.result is not None and self._result_env_version != env.version
        if plan_stale:
            agent.invalidate_plan()
            self.navigating = False
            self._notify("Environment changed: path invalidated and navigation stopped. "
                         "Press P to re-plan.", error=True)
        if plan_stale or result_stale:
            self._set_result(None)

    def plan(self) -> bool:
        """Plan with the selected algorithm and refresh the comparison panel."""
        self.sync_agent()
        env, agent = self.env, self.agent
        if agent is None:
            self._notify("No start position: press 2, then click a cell.", error=True)
            return False
        if env.goal is None:
            self._notify("No goal position: press 3, then click a cell.", error=True)
            return False
        self.navigating = False
        if agent.position == env.goal:
            agent.reset()  # already there: plan the trip again from the start
        if agent.goal != env.goal:
            agent.set_goal(env.goal)

        result = agent.plan(self.algorithm)
        self._set_result(result)
        self.comparison = compare_algorithms(
            env, agent.position, env.goal, repeats=COMPARISON_REPEATS
        )
        if result.found:
            self._notify(
                f"{result.algorithm}: {result.path_length} moves, "
                f"{result.nodes_explored} cells explored, {result.time_ms:.2f} ms planning."
            )
            return True
        self._notify(
            f"Goal unreachable from {agent.position}: {result.algorithm} explored all "
            f"{result.nodes_explored} reachable cells.", error=True
        )
        return False

    def toggle_navigation(self) -> None:
        """Space: start, pause or resume."""
        if self.navigating:
            self.navigating = False
            self._notify("Paused.")
            return
        agent = self.agent
        if agent is not None and agent.state is AgentState.ARRIVED:
            self._notify("Agent already arrived. Press X to reset it.")
            return
        if agent is None or not agent.has_plan:
            if not self.plan():
                return
        self.navigating = True
        self._step_accumulator = 0.0
        self._notify(f"Navigating at {self.speed} moves/s.")

    def single_step(self) -> None:
        """N: pause and advance exactly one cell (planning first if needed)."""
        self.navigating = False
        agent = self.agent
        if agent is None or not agent.has_plan:
            if not self.plan():
                return
            agent = self.agent
        if agent.step():
            self._after_move()

    def reset_agent(self) -> None:
        if self.agent is None:
            self._notify("No agent: set a start position first.", error=True)
            return
        self.agent.reset()
        self.navigating = False
        self._set_result(None)
        self._notify("Agent reset to start.")

    def update(self, dt: float) -> None:
        """Advance navigation by elapsed time ``dt`` (seconds)."""
        agent = self.agent
        if not self.navigating or agent is None:
            return
        if not agent.has_plan:
            self.navigating = False
            return
        self._step_accumulator += dt
        interval = 1.0 / self.speed
        while self._step_accumulator >= interval and agent.has_plan:
            self._step_accumulator -= interval
            if not agent.step():
                self.navigating = False
                break
            self._after_move()

    def _after_move(self) -> None:
        agent = self.agent
        if agent is not None and agent.state is AgentState.ARRIVED:
            self.navigating = False
            self._notify(f"Arrived at goal {agent.position} after {agent.steps_taken} moves.")

    def _set_result(self, result: SearchResult | None) -> None:
        self.result = result
        self._result_env_version = self.env.version
        if result is None:
            self.comparison = []
        self._overlay_version += 1

    # ------------------------------------------------------------------ #
    # Geometry: pixel <-> cell conversion
    # ------------------------------------------------------------------ #
    def cell_size(self) -> int:
        return max(1, min(GRID_AREA // self.env.cols, GRID_AREA // self.env.rows))

    def grid_origin(self) -> tuple[int, int]:
        """Top-left pixel of the grid, centred inside the grid area."""
        size = self.cell_size()
        x = (GRID_AREA - size * self.env.cols) // 2
        y = (GRID_AREA - size * self.env.rows) // 2
        return x, y

    def pixel_to_cell(self, x: int, y: int) -> Position | None:
        ox, oy = self.grid_origin()
        size = self.cell_size()
        if x < ox or y < oy:
            return None
        pos = ((y - oy) // size, (x - ox) // size)
        return pos if self.env.in_bounds(pos) else None

    def cell_rect(self, pos: Position) -> pygame.Rect:
        ox, oy = self.grid_origin()
        size = self.cell_size()
        row, col = pos
        return pygame.Rect(ox + col * size, oy + row * size, size, size)

    # ------------------------------------------------------------------ #
    # Input handling
    # ------------------------------------------------------------------ #
    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self._running = False
        elif event.type == pygame.MOUSEMOTION:
            self.hover = self.pixel_to_cell(*event.pos)
            if self._paint_value is not None and self.hover is not None:
                self._paint(self.hover)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            cell = self.pixel_to_cell(*event.pos)
            if cell is None:
                return
            if event.button == 1:
                self._on_left_click(cell)
            elif event.button == 3:
                self._erase(cell)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self._paint_value = None
        elif event.type == pygame.KEYDOWN:
            self._on_key(event.key)

    def _agent_cell(self) -> Position | None:
        return self.agent.position if self.agent is not None else None

    def _on_left_click(self, cell: Position) -> None:
        if self.mode is EditMode.OBSTACLE:
            # Validate the first click explicitly so the user sees why it fails.
            if cell in (self.env.start, self.env.goal):
                self._notify("Cannot place an obstacle on start/goal.", error=True)
                return
            if cell == self._agent_cell() and not self.env.is_obstacle(cell):
                self._notify("Cannot place an obstacle on the agent.", error=True)
                return
            self._paint_value = Cell.FREE if self.env.is_obstacle(cell) else Cell.OBSTACLE
            self._paint(cell)
        elif self.mode is EditMode.START:
            self._attempt(lambda: self.env.set_start(cell), f"Start set to {cell}.")
        else:
            self._attempt(lambda: self.env.set_goal(cell), f"Goal set to {cell}.")

    def _paint(self, cell: Position) -> None:
        """Apply the current drag action. Start/goal/agent cells are skipped silently."""
        if cell in (self.env.start, self.env.goal, self._agent_cell()):
            return
        if self._paint_value is Cell.OBSTACLE:
            self.env.add_obstacle(cell)
        else:
            self.env.remove_obstacle(cell)

    def _erase(self, cell: Position) -> None:
        """Right click: clear whatever occupies the cell."""
        if cell == self.env.start:
            self.env.clear_start()
            self._notify("Start removed.")
        elif cell == self.env.goal:
            self.env.clear_goal()
            self._notify("Goal removed.")
        else:
            self.env.remove_obstacle(cell)

    def _on_key(self, key: int) -> None:
        env = self.env
        # ---- V1 editing keys
        if key in (pygame.K_ESCAPE, pygame.K_q):
            self._running = False
        elif key == pygame.K_m:
            self.next_mode = "multi"
            self._running = False
        elif key == pygame.K_1:
            self._set_mode(EditMode.OBSTACLE)
        elif key == pygame.K_2:
            self._set_mode(EditMode.START)
        elif key == pygame.K_3:
            self._set_mode(EditMode.GOAL)
        elif key == pygame.K_r:
            env.reset()
            self._notify("Environment reset.")
        elif key == pygame.K_c:
            env.clear_obstacles()
            self._notify("Obstacles cleared.")
        elif key == pygame.K_g:
            n = env.generate_random_obstacles(self.density)
            self._notify(f"Generated {n} random obstacles.")
        elif key == pygame.K_LEFTBRACKET:
            self.density = max(0.0, round(self.density - DENSITY_STEP, 2))
            self._notify(f"Random density: {self.density:.0%}")
        elif key == pygame.K_RIGHTBRACKET:
            self.density = min(0.9, round(self.density + DENSITY_STEP, 2))
            self._notify(f"Random density: {self.density:.0%}")
        elif key in (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT):
            d_rows = {pygame.K_UP: 1, pygame.K_DOWN: -1}.get(key, 0)
            d_cols = {pygame.K_RIGHT: 1, pygame.K_LEFT: -1}.get(key, 0)
            rows, cols = env.rows + d_rows, env.cols + d_cols
            self._attempt(lambda: env.resize(rows, cols), f"Resized to {rows} x {cols}.")
            self.hover = None
        # ---- V2 navigation keys
        elif key == pygame.K_a:
            names = list(ALGORITHMS)
            self.algorithm = names[(names.index(self.algorithm) + 1) % len(names)]
            self._notify(f"Algorithm: {self.algorithm}. Press P to plan.")
        elif key == pygame.K_p:
            self.plan()
        elif key == pygame.K_SPACE:
            self.toggle_navigation()
        elif key == pygame.K_n:
            self.single_step()
        elif key == pygame.K_x:
            self.reset_agent()
        elif key == pygame.K_e:
            self.show_explored = not self.show_explored
            self._overlay_version += 1
            self._notify(f"Explored cells {'shown' if self.show_explored else 'hidden'}.")
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.speed_index = max(0, self.speed_index - 1)
            self._notify(f"Speed: {self.speed} moves/s")
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
            self._notify(f"Speed: {self.speed} moves/s")

    def _set_mode(self, mode: EditMode) -> None:
        self.mode = mode
        self._notify(f"Mode: {mode.value}")

    def _attempt(self, action, success_message: str) -> None:
        """Run an environment action and report success or the validation error."""
        try:
            action()
        except GridError as exc:
            self._notify(str(exc), error=True)
        else:
            self._notify(success_message)

    def _notify(self, text: str, error: bool = False) -> None:
        self._message = text
        self._message_is_error = error
        self._message_time = pygame.time.get_ticks() / 1000

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def draw(self, screen: pygame.Surface) -> None:
        screen.fill(BG)
        screen.blit(self._grid_surface(), (0, 0))
        self._draw_dynamic(screen)
        self._draw_panel(screen)

    def _grid_surface(self) -> pygame.Surface:
        """Cells, explored overlay, path, start and goal: cached between frames."""
        env = self.env
        key = (env.version, env.rows, env.cols, self._overlay_version)
        if self._grid_cache is not None and key == self._grid_cache_key:
            return self._grid_cache

        surface = pygame.Surface((GRID_AREA, GRID_AREA))
        surface.fill(BG)
        size = self.cell_size()
        draw_lines = size >= 6  # lines would swamp very small cells
        explored = set(self.result.explored) if self.result and self.show_explored else set()
        for r in range(env.rows):
            for c in range(env.cols):
                rect = self.cell_rect((r, c))
                if env.is_obstacle((r, c)):
                    color = OBSTACLE_COLOR
                elif (r, c) in explored:
                    color = EXPLORED_COLOR
                else:
                    color = FREE_COLOR
                pygame.draw.rect(surface, color, rect)
                if draw_lines:
                    pygame.draw.rect(surface, GRID_LINE, rect, 1)

        if self.result is not None and self.result.found:
            inset = max(1, size // 3)
            for cell in self.result.path:
                pygame.draw.rect(surface, PATH_COLOR, self.cell_rect(cell).inflate(-inset, -inset))

        inset = max(1, size // 6)
        for pos, color in ((env.start, START_COLOR), (env.goal, GOAL_COLOR)):
            if pos is not None:
                pygame.draw.rect(surface, color, self.cell_rect(pos).inflate(-inset, -inset))

        self._grid_cache, self._grid_cache_key = surface, key
        return surface

    def _draw_dynamic(self, screen: pygame.Surface) -> None:
        """Things that change every frame: agent and hover highlight."""
        if self.agent is not None:
            rect = self.cell_rect(self.agent.position)
            # Never smaller than 5 px so the agent stays visible on 100x100 grids.
            radius = max(5, rect.width // 2 - max(1, rect.width // 8))
            pygame.draw.circle(screen, (255, 255, 255), rect.center, radius + 2)
            pygame.draw.circle(screen, AGENT_COLOR, rect.center, radius)
        if self.hover is not None:
            pygame.draw.rect(screen, HOVER_COLOR, self.cell_rect(self.hover), 2)

    def _draw_panel(self, screen: pygame.Surface) -> None:
        x0 = GRID_AREA
        pygame.draw.rect(screen, PANEL_BG, (x0, 0, PANEL_WIDTH, GRID_AREA))
        left, right = x0 + 20, x0 + 300
        y = 18

        def text(s: str, x: int, y: int, color=TEXT, font=None) -> None:
            screen.blit((font or self.small_font).render(s, True, color), (x, y))

        def section(title: str, lines: list[tuple[str, tuple]], x: int, y: int) -> int:
            text(title, x, y, MUTED)
            y += 20
            for s, color in lines:
                text(s, x, y, color, self.font)
                y += 22
            return y + 10

        # ---- Left column: status
        text("Grid World V2", left, y, font=self.title_font)
        y += 36
        s = self.env.stats()
        y = section("ENVIRONMENT", [
            (f"Size: {s.rows} x {s.cols}  ({s.total_cells} cells)", TEXT),
            (f"Obstacles: {s.obstacle_count} ({s.obstacle_density:.1%})", TEXT),
            (f"Start: {s.start if s.start else '—'}", START_COLOR),
            (f"Goal: {s.goal if s.goal else '—'}", GOAL_COLOR),
            (f"Hover: {self.hover if self.hover else '—'}", TEXT),
            (f"Edit mode: {self.mode.value}", HOVER_COLOR),
            (f"Random density: {self.density:.0%}", TEXT),
        ], left, y)

        agent = self.agent
        if agent is None:
            state_text, progress, position = "No agent (set a start)", "—", "—"
        else:
            state_text = agent.state.value
            if agent.has_plan:
                state_text += "  (running)" if self.navigating else "  (paused)"
            position = str(agent.position)
            total = len(agent.path) - 1 if agent.path else 0
            progress = f"{total - len(agent.remaining_path)} / {total}" if total else "—"
        state_color = ERROR if agent and agent.state is AgentState.UNREACHABLE else OK
        result = self.result
        y = section("NAVIGATION", [
            (f"Algorithm: {self.algorithm}", HOVER_COLOR),
            (f"Agent state: {state_text}", state_color),
            (f"Agent position: {position}", AGENT_COLOR if agent else TEXT),
            (f"Path progress: {progress}", TEXT),
            (f"Speed: {self.speed} moves/s", TEXT),
            (f"Planning time: {result.time_ms:.3f} ms" if result else "Planning time: —", TEXT),
            (f"Frame draw time: {self.draw_ms:.2f} ms", MUTED),
        ], left, y)

        # ---- Right column: controls
        ry = 18
        for title, rows in (
            ("EDITING CONTROLS", (
                ("1 / 2 / 3", "obstacle / start / goal"),
                ("L / R click", "apply mode / erase"),
                ("G", "random obstacles"),
                ("[ / ]", "density - / +"),
                ("C", "clear obstacles"),
                ("R", "reset environment"),
                ("Up / Down", "rows + / -"),
                ("Right / Left", "cols + / -"),
                ("Esc / Q", "quit"),
            )),
            ("NAVIGATION CONTROLS", (
                ("A", "cycle algorithm"),
                ("P", "plan path"),
                ("Space", "start / pause / resume"),
                ("N", "single step"),
                ("X", "reset agent"),
                ("- / =", "speed - / +"),
                ("E", "toggle explored cells"),
                ("M", "multi / networked mode"),
            )),
        ):
            text(title, right, ry, MUTED)
            ry += 20
            for k, action in rows:
                text(k, right, ry, HOVER_COLOR)
                text(action, right + 95, ry, TEXT)
                ry += 19
            ry += 10

        # ---- Bottom: algorithm comparison
        y = max(y, ry) + 4
        text("ALGORITHM COMPARISON  (same start/goal; median planning time, "
             f"{COMPARISON_REPEATS} runs)", left, y, MUTED)
        y += 22
        cols = (0, 90, 150, 215, 300, 400)
        for i, h in enumerate(("Algorithm", "Found", "Moves", "Cost", "Explored", "Time (ms)")):
            text(h, left + cols[i], y, MUTED)
        y += 20
        if not self.comparison:
            text("Press P to plan and compare.", left, y, MUTED)
        for res, median_ms in self.comparison:
            color = HOVER_COLOR if res.algorithm == self.algorithm else TEXT
            cells = (
                res.algorithm,
                "yes" if res.found else "no",
                "—" if res.path_length is None else str(res.path_length),
                "—" if math.isinf(res.path_cost) else f"{res.path_cost:g}",
                str(res.nodes_explored),
                f"{median_ms:.3f}",
            )
            for i, cell in enumerate(cells):
                text(cell, left + cols[i], y, color)
            y += 20

        # ---- Status message, fading out after a few seconds.
        age = pygame.time.get_ticks() / 1000 - self._message_time
        if age < MESSAGE_SECONDS:
            color = ERROR if self._message_is_error else OK
            self._draw_wrapped(screen, self._message, color, left, GRID_AREA - 52)

    def _draw_wrapped(
        self, screen: pygame.Surface, text: str, color, x: int, y: int
    ) -> None:
        """Render text word-wrapped to the panel width."""
        max_width = PANEL_WIDTH - 40
        words, current = text.split(), ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if self.small_font.size(candidate)[0] > max_width and current:
                screen.blit(self.small_font.render(current, True, color), (x, y))
                y += 20
                current = word
            else:
                current = candidate
        if current:
            screen.blit(self.small_font.render(current, True, color), (x, y))
