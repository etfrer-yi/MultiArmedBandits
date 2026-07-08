"""
Simulation runner.

Runs multiple independent episodes of a bandit agent against a bandit
environment, and returns per-step statistics averaged across episodes.
"""

import numpy as np

from bandits.agents.base import Agent
from bandits.environment import BanditEnvironment


def run_simulation(
    agent: Agent,
    env: BanditEnvironment,
    n_runs: int = 500,
    n_steps: int = 2000,
) -> dict[str, np.ndarray]:
    """
    Benchmark `agent` on `env` over `n_runs` independent runs.

    At the start of each run:
      - the environment resamples its arm means (env.reset)
      - the agent resets its internal estimates (agent.reset)

    Parameters
    ----------
    agent : Agent
        Any Agent subclass instance.
    env : BanditEnvironment
        The bandit environment.
    n_runs : int
        Number of independent runs to average over.
    n_steps : int
        Number of time steps per run.

    Returns
    -------
    dict with keys:
        "avg_reward"  : np.ndarray of shape (n_steps,)
            Mean reward at each step, averaged over runs.
        "avg_optimal" : np.ndarray of shape (n_steps,)
            Fraction of steps where the optimal arm was chosen.
    """
    # Rows are runs, columns are steps
    rewards = np.zeros((n_runs, n_steps))
    optimal = np.zeros((n_runs, n_steps))

    for run in range(n_runs):
        env.reset()
        agent.reset()

        for step in range(n_steps):
            action = agent.select_action()
            reward = env.step(action)
            agent.update(action, reward)

            rewards[run, step] = reward
            optimal[run, step] = int(action == env.optimal_action)

    return {
        # Sum over rows for each column
        # Each column represent all runs for a single step i (= ith column)
        "avg_reward": rewards.mean(axis=0),
        "avg_optimal": optimal.mean(axis=0),
    }
