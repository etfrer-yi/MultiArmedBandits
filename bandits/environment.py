"""
Bandit environment.

Each arm produces rewards drawn from a Gaussian distribution N(mu_i, 1),
where each mu_i is itself drawn from N(0, 1) at the start of every run.
"""

import numpy as np


class BanditEnvironment:
    """
    k-armed Gaussian bandit.

    Parameters
    ----------
    k : int
        Number of arms.
    seed : int | None
        Optional RNG seed for reproducibility of a single instance.
    """

    def __init__(self, k: int = 10, seed: int | None = None) -> None:
        self.k = k
        self._rng = np.random.default_rng(seed)
        self.means: np.ndarray = np.array([])
        self.reset()

    def reset(self) -> None:
        """Resample arm means. Call at the start of every independent run."""
        self.means = self._rng.standard_normal(self.k)

    def step(self, action: int) -> float:
        """
        Pull arm `action` and return a stochastic reward.

        Parameters
        ----------
        action : int
            Index of the arm to pull (0-indexed).

        Returns
        -------
        float
            Reward drawn from N(means[action], 1).
        """
        if not (0 <= action < self.k):
            raise ValueError(f"Action {action} out of range [0, {self.k - 1}].")
        return float(self._rng.normal(loc=self.means[action], scale=1.0))

    @property
    def optimal_action(self) -> int:
        """Index of the arm with the highest true mean."""
        return int(np.argmax(self.means))
