# src/warehouse_rl/ui.py
from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from typing import Any, Callable, Optional

import pygame

from .config import (
    GRID_WIDTH,
    GRID_HEIGHT,
    START_POS,
    GOAL_POS,
    SPILL_POS,
)

from .env import WarehouseEnv
from .agent import QLearningAgent


# -------------------------
# UI constants / styling
# -------------------------
MARGIN = 40
CELL_SIZE = 120  # You can lower this if the window is too big on your screen
FPS = 60

BG_COLOR = (245, 245, 245)
GRID_COLOR = (180, 180, 180)
TEXT_COLOR = (25, 25, 25)
GOAL_COLOR = (140, 200, 130)   # green-ish
SPILL_COLOR = (210, 130, 130)  # red-ish
AGENT_COLOR = (70, 140, 230)   # blue-ish
BTN_COLOR = (230, 230, 230)
BTN_BORDER = (170, 170, 170)


# Try to reuse env action list if it exists; otherwise default to 4 actions.
try:
    from .env import ACTIONS  # type: ignore
except Exception:
    ACTIONS = [0, 1, 2, 3]


@dataclass
class Button:
    rect: pygame.Rect
    label: str
    callback: Callable[[], None]

    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        pygame.draw.rect(screen, BTN_COLOR, self.rect, border_radius=6)
        pygame.draw.rect(screen, BTN_BORDER, self.rect, 2, border_radius=6)

        text = font.render(self.label, True, TEXT_COLOR)
        tx = self.rect.centerx - text.get_width() // 2
        ty = self.rect.centery - text.get_height() // 2
        screen.blit(text, (tx, ty))

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                try:
                    self.callback()
                except Exception:
                    import traceback
                    print("[Button callback crashed]")
                    traceback.print_exc()


class Slider:
    """Simple horizontal slider."""

    def __init__(
        self,
        x: int,
        y: int,
        w: int,
        min_v: float,
        max_v: float,
        init_v: float,
        label: str,
    ):
        self.x = x
        self.y = y
        self.w = w
        self.h = 10
        self.min_v = float(min_v)
        self.max_v = float(max_v)
        self.value = float(init_v)
        self.label = label

        self.knob_r = 10
        self.dragging = False

    def _value_to_x(self, v: float) -> int:
        t = (v - self.min_v) / (self.max_v - self.min_v)
        t = max(0.0, min(1.0, t))
        return int(self.x + t * self.w)

    def _x_to_value(self, px: int) -> float:
        t = (px - self.x) / float(self.w)
        t = max(0.0, min(1.0, t))
        return self.min_v + t * (self.max_v - self.min_v)

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            knob_x = self._value_to_x(self.value)
            knob_rect = pygame.Rect(knob_x - self.knob_r, self.y - self.knob_r, self.knob_r * 2, self.knob_r * 2)
            if knob_rect.collidepoint(event.pos):
                self.dragging = True

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False

        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.value = self._x_to_value(event.pos[0])

    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        # label + current value
        label = f"{self.label}: {self.value:.2f}" if self.label.lower().startswith("epsilon") else f"{self.label}: {self.value:.2f}"
        text = font.render(label, True, TEXT_COLOR)
        screen.blit(text, (self.x, self.y - 28))

        # track
        pygame.draw.rect(screen, (210, 210, 210), pygame.Rect(self.x, self.y, self.w, self.h), border_radius=5)

        # knob
        knob_x = self._value_to_x(self.value)
        pygame.draw.circle(screen, (160, 160, 160), (knob_x, self.y + self.h // 2), self.knob_r)


class WarehouseUI:
    """
    Renders:
      - grid with goal/spill cells
      - agent position
      - UI controls (buttons + sliders)
    """

    def __init__(self) -> None:
        pygame.init()

        width = MARGIN * 2 + CELL_SIZE * GRID_WIDTH
        height = MARGIN * 2 + CELL_SIZE * GRID_HEIGHT + 190

        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Warehouse Q-Learning — Visualizer")
        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont("arial", 18)
        self.bigfont = pygame.font.SysFont("arial", 26, bold=True)

        # RL
        self.env = WarehouseEnv()
        self.agent = QLearningAgent()

        self.running = False
        self.episode = 0
        self.step_count = 0
        self.state = self.env.reset()

        # UI Controls
        btn_y = height - 150
        self.buttons: list[Button] = [
            Button(
                rect=pygame.Rect(MARGIN, btn_y, 140, 44),
                label="Run / Pause",
                callback=self.toggle_run,
            ),
            Button(
                rect=pygame.Rect(MARGIN + 170, btn_y, 140, 44),
                label="Reset",
                callback=self.reset_episode,
            ),
            Button(
                rect=pygame.Rect(MARGIN + 340, btn_y, 140, 44),
                label="Step",
                callback=self.step_once,
            ),
        ]

        # speed slider controls how many RL steps we do per frame (1..8)
        self.slider_speed = Slider(MARGIN, btn_y + 85, 260, 1.0, 8.0, 1.0, "Speed x")
        self.slider_epsilon = Slider(MARGIN + 320, btn_y + 85, 260, 0.0, 1.0, 0.20, "Epsilon")

    # -------------------------
    # Button callbacks
    # -------------------------
    def toggle_run(self) -> None:
        self.running = not self.running

    def reset_episode(self) -> None:
        self.running = False
        self.state = self.env.reset()
        self.step_count = 0
        self.episode += 1

    def step_once(self) -> None:
        # single RL step even if paused
        self._step_rl_once()

    # -------------------------
    # Grid drawing helpers
    # -------------------------
    def cell_to_pixel(self, x: int, y: int) -> tuple[int, int]:
        # grid coords are (1..W, 1..H)
        px = MARGIN + (x - 1) * CELL_SIZE
        py = MARGIN + (y - 1) * CELL_SIZE
        return px, py

    def draw_grid(self) -> None:
        for x in range(1, GRID_WIDTH + 1):
            for y in range(1, GRID_HEIGHT + 1):
                px, py = self.cell_to_pixel(x, y)
                rect = pygame.Rect(px, py, CELL_SIZE, CELL_SIZE)

                if (x, y) == GOAL_POS:
                    pygame.draw.rect(self.screen, GOAL_COLOR, rect)
                elif (x, y) == SPILL_POS:
                    pygame.draw.rect(self.screen, SPILL_COLOR, rect)
                else:
                    pygame.draw.rect(self.screen, (255, 255, 255), rect)

                pygame.draw.rect(self.screen, GRID_COLOR, rect, 2)

                # label (x,y)
                lbl = self.font.render(f"({x},{y})", True, TEXT_COLOR)
                self.screen.blit(lbl, (px + 8, py + 8))

    def _extract_xy(self, state: Any) -> tuple[int, int]:
        # handle a few possible state formats
        if isinstance(state, tuple) and len(state) >= 2:
            return int(state[0]), int(state[1])
        if isinstance(state, dict) and "x" in state and "y" in state:
            return int(state["x"]), int(state["y"])
        # fallback: assume start
        return int(START_POS[0]), int(START_POS[1])

    def draw_agent(self, state: Any) -> None:
        x, y = self._extract_xy(state)
        px, py = self.cell_to_pixel(x, y)
        cx = px + CELL_SIZE // 2
        cy = py + CELL_SIZE // 2
        pygame.draw.circle(self.screen, AGENT_COLOR, (cx, cy), int(CELL_SIZE * 0.14))

    # -------------------------
    # RL stepping (API-tolerant)
    # -------------------------
    def _choose_action(self, state: Any, epsilon: float) -> Any:
        """Pick action using whatever your agent supports, without crashing on arg mismatch."""
        # store epsilon if agent supports it
        if hasattr(self.agent, "epsilon"):
            try:
                setattr(self.agent, "epsilon", float(epsilon))
            except Exception:
                pass

        if hasattr(self.agent, "choose_action"):
            try:
                return self.agent.choose_action(state, epsilon)
            except TypeError:
                return self.agent.choose_action(state)

        if hasattr(self.agent, "select_action"):
            # your agent is select_action(state) only
            return self.agent.select_action(state)

        if hasattr(self.agent, "act"):
            try:
                return self.agent.act(state, epsilon)
            except TypeError:
                return self.agent.act(state)

        return random.choice(ACTIONS)

    def _update_agent(self, s: Any, a: Any, r: float, ns: Any, done: bool) -> None:
        if hasattr(self.agent, "update"):
            try:
                self.agent.update(s, a, r, ns, done)
                return
            except TypeError:
                pass

        if hasattr(self.agent, "learn"):
            try:
                self.agent.learn(s, a, r, ns, done)
                return
            except TypeError:
                pass

        # else: no update method (fine for UI demo)

    def _step_rl_once(self) -> None:
        epsilon = float(self.slider_epsilon.value)
        action = self._choose_action(self.state, epsilon)

        out = self.env.step(action)

        # env.step might return 3 or 4 items
        if isinstance(out, tuple) and len(out) == 3:
            next_state, reward, done = out
        elif isinstance(out, tuple) and len(out) >= 4:
            next_state, reward, done, _info = out[0], out[1], out[2], out[3]
        else:
            # unknown API: pause instead of crashing
            print("[UI] env.step returned unexpected value:", out)
            self.running = False
            return

        try:
            self._update_agent(self.state, action, float(reward), next_state, bool(done))
        except Exception:
            # don’t hard crash the UI
            import traceback
            print("[UI] agent update crashed (pausing)")
            traceback.print_exc()
            self.running = False

        self.state = next_state
        self.step_count += 1

        if done:
            self.reset_episode()

    # -------------------------
    # Main loop
    # -------------------------
    def draw_ui(self, status_text: str) -> None:
        for b in self.buttons:
            b.draw(self.screen, self.font)

        self.slider_speed.draw(self.screen, self.font)
        self.slider_epsilon.draw(self.screen, self.font)

        t = self.bigfont.render(status_text, True, TEXT_COLOR)
        self.screen.blit(t, (MARGIN, self.screen.get_height() - 50))

    def run(self) -> None:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

                for b in self.buttons:
                    b.handle_event(event)

                self.slider_speed.handle_event(event)
                self.slider_epsilon.handle_event(event)

            # if running: do N steps per frame (controlled by speed slider)
            if self.running:
                steps_this_frame = max(1, int(round(self.slider_speed.value)))
                for _ in range(steps_this_frame):
                    self._step_rl_once()

            self.screen.fill(BG_COLOR)
            self.draw_grid()
            self.draw_agent(self.state)

            status = (
                f"{'RUNNING' if self.running else 'PAUSED'} | "
                f"Episode: {self.episode} | "
                f"Steps: {self.step_count} | "
                f"Epsilon: {self.slider_epsilon.value:.2f}"
            )
            self.draw_ui(status)

            pygame.display.flip()
            self.clock.tick(FPS)

    # Back-compat with your earlier command/tests
    def run_demo(self) -> None:
        self.run()


if __name__ == "__main__":
    WarehouseUI().run()