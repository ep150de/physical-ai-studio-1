# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Vectorized Gym interface for headless parallel RL simulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class VectorGym(ABC):
    """Batched environment contract for parallel RL rollouts (CPU OpenMP or XPU/SYCL)."""

    obs_dim: int
    critic_dim: int
    act_dim: int

    @property
    @abstractmethod
    def num_envs(self) -> int:
        """Number of parallel environment instances."""

    @abstractmethod
    def reset(self, ids: np.ndarray | None = None) -> np.ndarray:
        """Reset all (or selected) environments and return actor observations [N, obs_dim]."""

    @abstractmethod
    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance all environments one control step.

        Returns:
            (obs [N, obs_dim], reward [N], done [N], info dict with 'timeout' and optional 'terminal_cobs').
        """

    @abstractmethod
    def critic_observation(self) -> np.ndarray:
        """Return clean asymmetric privileged critic observations [N, critic_dim]."""

    def set_iteration(self, iteration: int) -> dict[str, float]:
        """Update curriculum parameters for the given training iteration."""
        return {}

    def close(self) -> None:
        """Release underlying native simulator resources."""
