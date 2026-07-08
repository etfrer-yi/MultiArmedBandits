"""
Gradient Bandit agent.

Maintains a *preference* H(a) for each arm and selects arms according to a
softmax (Gibbs / Boltzmann) distribution:

    π(a) = exp(H(a)) / Σ_b exp(H(b))

After observing reward R at step t, preferences are updated via stochastic
gradient ascent on expected reward:

    H(a) ← H(a) + α * (R − R̄) * (1{A=a} − π(a))

where α is the learning-rate step-size and R̄ is a baseline — the running
average of all rewards received so far.  The baseline is optional; without
it learning still converges but is typically slower.

Reference: Sutton & Barto, "Reinforcement Learning: An Introduction",
           2nd ed., Section 2.8.
"""

import numpy as np

from bandits.agents.base import Agent


class GradientBanditAgent(Agent):
    """
    Gradient Bandit agent with optional reward baseline.

    Parameters
    ----------
    k : int
        Number of arms.
    alpha : float
        Step-size / learning rate (>0).
    use_baseline : bool
        If True (default), subtract a running-average baseline from the
        reward before computing the preference update.  Disabling this
        still converges but usually performs worse.
    seed : int | None
        Optional RNG seed.
    """

    def __init__(
        self,
        k: int = 10,
        alpha: float = 0.1,
        use_baseline: bool = True,
        seed: int | None = None,
    ) -> None:
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}.")
        self.alpha = alpha
        self.use_baseline = use_baseline
        self._seed = seed
        super().__init__(k)

    def _reset(self) -> None:
        self._rng = np.random.default_rng(self._seed)
        self._h: np.ndarray = np.zeros(self.k)   # preferences H(a)
        self._pi: np.ndarray = np.full(self.k, 1.0 / self.k)  # softmax probs
        self._reward_avg: float = 0.0            # running average reward (baseline)
        self._t: int = 0                         # total steps elapsed

    def _softmax(self) -> np.ndarray:
        """Numerically stable softmax over preferences."""
        h_shifted = self._h - np.max(self._h)
        exp_h = np.exp(h_shifted)
        return exp_h / exp_h.sum()

    def select_action(self) -> int:
        self._pi = self._softmax()
        return int(self._rng.choice(self.k, p=self._pi))

    def update(self, action: int, reward: float) -> None:
        self._t += 1

        # Update baseline (incremental mean of all rewards)
        baseline = self._reward_avg
        if self.use_baseline:
            self._reward_avg += (reward - self._reward_avg) / self._t

        # Gradient update for all arms simultaneously
        # H(a) += α*(R - R̄) * (1{A=a} - π(a))
        indicator = np.zeros(self.k)
        indicator[action] = 1.0

        delta = reward - (baseline if self.use_baseline else 0.0)
        self._h += self.alpha * delta * (indicator - self._pi)

    def __repr__(self) -> str:
        return (
            f"GradientBanditAgent(k={self.k}, alpha={self.alpha}, "
            f"use_baseline={self.use_baseline})"
        )
