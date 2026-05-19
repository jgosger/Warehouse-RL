"""
Entry point (non-UI smoke test).
Runs a short training loop to verify the environment + agent work.
"""

from warehouse_rl.agent import QLearningAgent
from warehouse_rl.config import MAX_STEPS
from warehouse_rl.env import WarehouseEnv


def train(episodes: int = 50):
    env = WarehouseEnv()
    agent = QLearningAgent()

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        for _ in range(MAX_STEPS):
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

            if done:
                break

        if (ep + 1) % 10 == 0:
            print(f"Episode {ep+1:>3} | total_reward={total_reward:>4}")

    return agent


if __name__ == "__main__":
    train()