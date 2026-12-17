"""Mapping between normalised policy actions in [-1, 1] and physical controls.

RL libraries expect symmetric, normalised action spaces. The environment, not the policy, owns
the conversion to steering angle and target speed, so every controller (RL or classical) is
subject to the same physical limits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ActionScaler:
    """Linear map between ``[steer, speed]`` in [-1, 1] and physical controls."""

    steer_max: float
    """Steering angle at action +1, in radians. Use the vehicle's real limit (``s_max``)."""
    speed_min: float
    """Target speed at action -1, m/s."""
    speed_max: float
    """Target speed at action +1, m/s."""

    def to_controls(self, action: NDArray[np.floating]) -> tuple[float, float]:
        """Normalised action -> (steering angle in rad, target speed in m/s).

        Out-of-range values are clipped to [-1, 1].

        Raises:
            ValueError: if the action is not shape (2,) or contains NaN/inf.
        """
        a = np.asarray(action, dtype=np.float64)
        if a.shape != (2,):
            raise ValueError(f"action must have shape (2,), got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"action contains non-finite values: {a}")
        steer_a, speed_a = np.clip(a, -1.0, 1.0)
        steer = float(steer_a) * self.steer_max
        speed = self.speed_min + (float(speed_a) + 1.0) / 2.0 * (self.speed_max - self.speed_min)
        return steer, speed

    def from_controls(self, steer: float, speed: float) -> NDArray[np.float32]:
        """Physical controls -> normalised action, clipped to [-1, 1].

        Lets classical controllers that think in radians and m/s drive the same environment.
        """
        steer_a = steer / self.steer_max
        speed_a = 2.0 * (speed - self.speed_min) / (self.speed_max - self.speed_min) - 1.0
        return np.clip(np.array([steer_a, speed_a], dtype=np.float32), -1.0, 1.0)
