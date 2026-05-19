"""
Configuration constants for the Warehouse RL environment.
"""

# Grid settings
GRID_WIDTH = 5
GRID_HEIGHT = 5

START_POS = (1, 1)
GOAL_POS = (5, 5)
SPILL_POS = (3, 3)

# Rewards
STEP_REWARD = -1
GOAL_REWARD = 10
SPILL_REWARD = -10

# Q-learning hyperparameters
ALPHA = 0.5      # Learning rate
GAMMA = 0.9      # Discount factor
EPSILON = 0.2    # Exploration rate
MAX_STEPS = 100