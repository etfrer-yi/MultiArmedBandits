"""
Abstract base class for all bandit agents.

New strategies (UCB, Thompson Sampling, gradient bandit, …) should subclass
Agent and implement `select_action` and `update`.
"""

from abc import ABC, abstractmethod


class Agent(ABC):
    """
    Base class for k-armed bandit agents.

    Parameters
    ----------
    k : int
        Number of arms.
    """

    def __init__(self, k: int = 10) -> None:
        self.k = k
        self.reset()

    def reset(self) -> None:
        """Reset internal state. Called at the start of every independent run."""
        self._reset()

    @abstractmethod
    def _reset(self) -> None:
        """Subclasses implement their own state initialisation here."""

    @abstractmethod
    def select_action(self) -> int:
        """
        Choose an arm to pull.

        Returns
        -------
        int
            Index of the chosen arm (0-indexed).
        """

    @abstractmethod
    def update(self, action: int, reward: float) -> None:
        """
        Update internal estimates after observing a reward.

        Parameters
        ----------
        action : int
            The arm that was pulled.
        reward : float
            The reward that was received.
        """

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(k={self.k})"
