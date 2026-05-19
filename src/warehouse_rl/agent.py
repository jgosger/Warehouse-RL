"""
Tabular Q-Learning agent implementation.
"""

import random
from warehouse_rl.config import ALPHA, GAMMA, EPSILON, GRID_WIDTH, GRID_HEIGHT
from warehouse_rl.env import ACTIONS


class QLearningAgent:
    def __init__(self, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}

        # Initialize Q-table for all state-action pairs
        for x in range(1, GRID_WIDTH + 1):
            for y in range(1, GRID_HEIGHT + 1):
                state = (x, y)
                for action in ACTIONS:
                    self.q_table[(state, action)] = 0.0

    def set_epsilon(self, epsilon):
        self.epsilon = max(0.0, min(1.0, float(epsilon)))

    def best_action(self, state):
        values = [self.q_table[(state, a)] for a in ACTIONS]
        max_value = max(values)
        best_actions = [a for a in ACTIONS if self.q_table[(state, a)] == max_value]
        return random.choice(best_actions), max_value

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(ACTIONS)
        return self.best_action(state)[0]

    def update(self, state, action, reward, next_state, done):
        current_q = self.q_table[(state, action)]

        if done:
            target = reward
        else:
            _, max_next_q = self.best_action(next_state)
            target = reward + self.gamma * max_next_q

        new_q = current_q + self.alpha * (target - current_q)
        self.q_table[(state, action)] = new_q
        return new_q