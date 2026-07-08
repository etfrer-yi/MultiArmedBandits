"""
Upper Confidence Bound (UCB1) agent.

Selects arms by maximising an upper confidence bound on the action-value
estimate:

    A_t = argmax_a [ Q(a) + c * sqrt( ln(t) / N(a) ) ]

where:
  - Q(a)  is the sample-average estimate for arm a
  - N(a)  is the number of times arm a has been pulled
  - t     is the current time step
  - c     is the exploration coefficient (>0)

Arms that have never been pulled are always selected first (their UCB is
treated as +inf), cycling through all k arms before the formula takes over.
"""

import numpy as np

from bandits.agents.base import Agent


class UCBAgent(Agent):
    """
    UCB1 agent with sample-average action-value estimates.

    Parameters
    ----------
    k : int
        Number of arms.
    c : float
        Exploration coefficient (>0). Larger values encourage more
        exploration. A value of 2.0 is the theoretically motivated default
        for bounded rewards; smaller values (0.5, 1.0) can work better in
        practice for Gaussian rewards.
    seed : int | None
        Optional RNG seed (used only for tie-breaking).
    """

    def __init__(self, k: int = 10, c: float = 1.0, seed: int | None = None) -> None:
        if c <= 0:
            raise ValueError(f"c must be > 0, got {c}.")
        self.c = c
        self._seed = seed
        super().__init__(k)

    def _reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._q: np.ndarray = np.zeros(self.k)   # sample-average estimates
        self._n: np.ndarray = np.zeros(self.k)   # pull counts
        self._t: int = 0                          # total steps elapsed

    def select_action(self) -> int:
        self._t += 1

        # Pull any arm that hasn't been tried yet (UCB = +inf)
        untried = np.where(self._n == 0)[0]
        if len(untried) > 0:
            # Break ties randomly among untried arms
            return int(self._rng.choice(untried))

        # UCB1 formula
        ln_t = np.log(self._t)
        ucb_values = self._q + self.c * np.sqrt(ln_t / self._n)

        # Break ties randomly
        max_ucb = np.max(ucb_values)
        best = np.where(ucb_values == max_ucb)[0]
        return int(self._rng.choice(best))

    def update(self, action: int, reward: float) -> None:
        self._n[action] += 1
        # Incremental sample-average update
        self._q[action] += (reward - self._q[action]) / self._n[action]

    def __repr__(self) -> str:
        return f"UCBAgent(k={self.k}, c={self.c})"
