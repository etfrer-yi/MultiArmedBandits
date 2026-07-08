"""
Epsilon-Greedy agent.

With probability ε the agent explores (uniform random arm selection);
with probability 1-ε it exploits (picks the arm with the highest
sample-average estimate). Ties in exploitation are broken randomly.

Action-value estimates are maintained as sample averages using an
incremental update rule: Q(a) ← Q(a) + (1/n) * (r - Q(a)).
"""

import numpy as np

from bandits.agents.base import Agent


class EpsilonGreedyAgent(Agent):
    """
    ε-Greedy agent with sample-average action-value estimates.

    Parameters
    ----------
    k : int
        Number of arms.
    epsilon : float
        Exploration probability in [0, 1].
    seed : int | None
        Optional RNG seed.
    """

    def __init__(self, k: int = 10, epsilon: float = 0.1, seed: int | None = None) -> None:
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}.")
        self.epsilon = epsilon
        self._seed = seed
        super().__init__(k)

    def _reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        # Optimistic initialisation at 0 — straightforward sample averages
        self._q: np.ndarray = np.zeros(self.k)   # estimated action values
        self._n: np.ndarray = np.zeros(self.k)   # pull counts per arm

    def select_action(self) -> int:
        if self._rng.random() < self.epsilon:
            # Explore: uniform random
            return int(self._rng.integers(0, self.k))
        # Exploit: greedy w/ random tie-breaking
        max_q = np.max(self._q)
        greedy_actions = np.where(self._q == max_q)[0]
        return int(self._rng.choice(greedy_actions))

    def update(self, action: int, reward: float) -> None:
        self._n[action] += 1
        # Incremental sample-average update
        self._q[action] += (reward - self._q[action]) / self._n[action]

    def __repr__(self) -> str:
        return f"EpsilonGreedyAgent(k={self.k}, epsilon={self.epsilon})"
