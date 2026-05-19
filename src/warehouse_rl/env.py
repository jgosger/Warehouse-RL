"""
Warehouse grid environment.
Handles state transitions and reward logic.
"""

from warehouse_rl.config import (
    GRID_WIDTH,
    GRID_HEIGHT,
    START_POS,
    GOAL_POS,
    SPILL_POS,
    STEP_REWARD,
    GOAL_REWARD,
    SPILL_REWARD,
)


ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]

DELTAS = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}


class WarehouseEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state = START_POS
        return self.state

    def in_bounds(self, x, y):
        return 1 <= x <= GRID_WIDTH and 1 <= y <= GRID_HEIGHT

    def step(self, action):
        dx, dy = DELTAS[action]
        x, y = self.state
        nx, ny = x + dx, y + dy

        if not self.in_bounds(nx, ny):
            nx, ny = x, y

        next_state = (nx, ny)

        if next_state == GOAL_POS:
            reward = GOAL_REWARD
            done = True
        elif next_state == SPILL_POS:
            reward = SPILL_REWARD
            done = False
        else:
            reward = STEP_REWARD
            done = False

        self.state = next_state
        return next_state, reward, done