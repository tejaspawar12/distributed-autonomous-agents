"""Pygame front-end for the grid-world environment.

Responsibilities are deliberately narrow:
  * translate mouse/keyboard input into ``GridEnvironment`` method calls
  * draw the environment and a side panel with stats and controls

All rules (bounds, overlaps, obstacle placement) live in the environment.
This module only catches the environment's exceptions and shows them.
"""

from __future__ import annotations

from enum import Enum

import pygame

from gridworld.environment import Cell, GridEnvironment, GridError, Position

# --- Layout -----------------------------------------------------------------
GRID_AREA = 720  # square drawing area for the grid, in pixels
PANEL_WIDTH = 320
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
TEXT = (230, 232, 236)
MUTED = (150, 156, 168)
ERROR = (255, 110, 110)
OK = (120, 210, 140)

DENSITY_STEP = 0.05
MESSAGE_SECONDS = 4.0


class EditMode(Enum):
    """What a left click does."""

    OBSTACLE = "Obstacle"
    START = "Start"
    GOAL = "Goal"


class GridWorldApp:
    """Interactive editor for a ``GridEnvironment``."""

    def __init__(self, env: GridEnvironment) -> None:
        self.env = env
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

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self) -> None:
        pygame.init()
        pygame.display.set_caption("Grid World — V1 Environment Engine")
        screen = pygame.display.set_mode(WINDOW_SIZE)
        clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 20)
        self.title_font = pygame.font.Font(None, 32)
        try:
            while self._running:
                for event in pygame.event.get():
                    self.handle_event(event)
                self.draw(screen)
                pygame.display.flip()
                clock.tick(FPS)
        finally:
            pygame.quit()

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

    def _on_left_click(self, cell: Position) -> None:
        if self.mode is EditMode.OBSTACLE:
            # Validate the first click explicitly so the user sees why it fails.
            if cell in (self.env.start, self.env.goal):
                self._notify("Cannot place an obstacle on start/goal.", error=True)
                return
            self._paint_value = Cell.FREE if self.env.is_obstacle(cell) else Cell.OBSTACLE
            self._paint(cell)
        elif self.mode is EditMode.START:
            self._attempt(lambda: self.env.set_start(cell), f"Start set to {cell}.")
        else:
            self._attempt(lambda: self.env.set_goal(cell), f"Goal set to {cell}.")

    def _paint(self, cell: Position) -> None:
        """Apply the current drag action. Start/goal cells are skipped silently."""
        if cell in (self.env.start, self.env.goal):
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
        if key in (pygame.K_ESCAPE, pygame.K_q):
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
        self._draw_grid(screen)
        self._draw_panel(screen)

    def _draw_grid(self, screen: pygame.Surface) -> None:
        env = self.env
        size = self.cell_size()
        draw_lines = size >= 6  # lines would swamp very small cells
        for r in range(env.rows):
            for c in range(env.cols):
                rect = self.cell_rect((r, c))
                color = OBSTACLE_COLOR if env.is_obstacle((r, c)) else FREE_COLOR
                pygame.draw.rect(screen, color, rect)
                if draw_lines:
                    pygame.draw.rect(screen, GRID_LINE, rect, 1)

        inset = max(1, size // 6)
        for pos, color in ((env.start, START_COLOR), (env.goal, GOAL_COLOR)):
            if pos is not None:
                pygame.draw.rect(screen, color, self.cell_rect(pos).inflate(-inset, -inset))

        if self.hover is not None:
            pygame.draw.rect(screen, HOVER_COLOR, self.cell_rect(self.hover), 2)

    def _draw_panel(self, screen: pygame.Surface) -> None:
        x0 = GRID_AREA
        pygame.draw.rect(screen, PANEL_BG, (x0, 0, PANEL_WIDTH, GRID_AREA))
        x = x0 + 20
        y = 20

        def line(text: str, color=TEXT, font=None, gap: int = 24) -> None:
            nonlocal y
            surface = (font or self.font).render(text, True, color)
            screen.blit(surface, (x, y))
            y += gap

        s = self.env.stats()
        line("Grid World", font=self.title_font, gap=36)

        line("STATISTICS", MUTED, self.small_font, 22)
        line(f"Size: {s.rows} rows x {s.cols} cols")
        line(f"Cells: {s.total_cells}")
        line(f"Obstacles: {s.obstacle_count} ({s.obstacle_density:.1%})")
        line(f"Free: {s.free_count}")
        line(f"Start: {s.start if s.start else '—'}", START_COLOR)
        line(f"Goal: {s.goal if s.goal else '—'}", GOAL_COLOR)
        line(f"Hover: {self.hover if self.hover else '—'}", gap=34)

        line("EDITING", MUTED, self.small_font, 22)
        line(f"Mode: {self.mode.value}", HOVER_COLOR)
        line(f"Random density: {self.density:.0%}", gap=34)

        line("CONTROLS", MUTED, self.small_font, 22)
        for keys, action in (
            ("1 / 2 / 3", "mode: obstacle/start/goal"),
            ("Left click", "apply mode (drag to paint)"),
            ("Right click", "erase cell"),
            ("G", "random obstacles"),
            ("[ / ]", "density - / +"),
            ("C", "clear obstacles"),
            ("R", "reset environment"),
            ("Up / Down", "rows + / -"),
            ("Right / Left", "cols + / -"),
            ("Esc / Q", "quit"),
        ):
            # Two columns, since the default font is proportional.
            screen.blit(self.small_font.render(keys, True, HOVER_COLOR), (x, y))
            screen.blit(self.small_font.render(action, True, TEXT), (x + 95, y))
            y += 20

        # Status message, fading out after a few seconds.
        age = pygame.time.get_ticks() / 1000 - self._message_time
        if age < MESSAGE_SECONDS:
            color = ERROR if self._message_is_error else OK
            self._draw_wrapped(screen, self._message, color, x, GRID_AREA - 70)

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
