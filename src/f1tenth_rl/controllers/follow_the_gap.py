"""Follow-the-Gap: the sensor-only classical baseline.

It sees exactly the observation the RL agents see (the min-pooled LiDAR in ``obs``) and nothing
else, so RL vs Follow-the-Gap is the like-for-like comparison (docs/decisions/0003).

Algorithm, each decision:

1. Take the LiDAR blocks within the forward sector.
2. **Safety bubble:** blank out every block within ``bubble_radius`` metres (by arc) of the
   closest return, so the car does not aim at a gap beside a near obstacle.
3. **Largest gap:** the longest run of consecutive blocks with range above ``gap_threshold``.
4. **Target:** a blend of the gap's centre and its farthest point (``centre_weight``).
5. **Steer** towards the target angle (``steer_gain``), clipped to the steering limit.
6. **Speed** grows with the free distance straight ahead and drops when steering hard.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from f1tenth_rl.controllers.base import Action, Obs
from f1tenth_rl.env.actions import ActionScaler
from f1tenth_rl.env.observation import ObservationSpec, lidar_block_angles


class FollowTheGapParams(BaseModel):
    """Tunable parameters (tuned on validation tracks only)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sector_half_angle: float = Field(default=math.radians(90), gt=0, le=2.35)
    """Only blocks within this angle of straight ahead are considered, radians."""
    bubble_radius: float = Field(default=0.6, ge=0)
    """Safety bubble around the closest return, metres."""
    gap_threshold: float = Field(default=2.0, gt=0)
    """Ranges above this count as free space, metres."""
    centre_weight: float = Field(default=0.5, ge=0, le=1)
    """Target = this * gap centre + (1 - this) * farthest point in the gap."""
    steer_gain: float = Field(default=1.0, gt=0)
    """Steering angle per radian of target angle."""
    ahead_half_angle: float = Field(default=math.radians(10), gt=0)
    """Sector used to measure the free distance straight ahead, radians."""
    speed_per_metre: float = Field(default=1.0, gt=0)
    """Target speed per metre of free distance ahead, m/s per m."""
    steer_slowdown: float = Field(default=0.5, ge=0, le=1)
    """Fractional speed reduction at full steering lock."""


class FollowTheGap:
    """Reactive gap-following on the env's LiDAR observation only."""

    def __init__(self, params: FollowTheGapParams, scaler: ActionScaler, spec: ObservationSpec):
        self.params = params
        self._scaler = scaler
        self._spec = spec
        angles = lidar_block_angles(spec.lidar_blocks)
        self._in_sector = np.abs(angles) <= params.sector_half_angle
        self._angles = angles[self._in_sector]
        self._ahead = np.abs(self._angles) <= params.ahead_half_angle
        if not np.any(self._ahead):
            raise ValueError("ahead_half_angle is narrower than one LiDAR block")

    @property
    def name(self) -> str:
        return "follow_the_gap"

    def reset(self, track: str) -> None:
        """Stateless between decisions; nothing to reset."""

    def act(self, obs: Obs, info: Mapping[str, Any]) -> Action:
        ranges = obs[: self._spec.lidar_blocks].astype(np.float64) * self._spec.lidar_max_range
        steer, speed = self.plan(ranges[self._in_sector])
        return self._scaler.from_controls(steer, speed)

    def plan(self, ranges: NDArray[np.float64]) -> tuple[float, float]:
        """Steering angle (rad) and target speed (m/s) from in-sector ranges (metres)."""
        p = self.params
        angles = self._angles
        free = ranges.copy()

        closest = int(np.argmin(free))
        if p.bubble_radius > 0:
            half_angle = math.atan2(p.bubble_radius, max(float(free[closest]), 1e-3))
            free[np.abs(angles - angles[closest]) <= half_angle] = 0.0

        start, end = _longest_run(free > p.gap_threshold)
        if end == start:  # no gap: head for the farthest remaining return
            target_angle = float(angles[int(np.argmax(free))])
        else:
            gap = slice(start, end)
            farthest = start + int(np.argmax(free[gap]))
            centre_angle = float(angles[start:end].mean())
            target_angle = p.centre_weight * centre_angle + (1 - p.centre_weight) * float(
                angles[farthest]
            )

        steer_max = self._scaler.steer_max
        steer = float(np.clip(p.steer_gain * target_angle, -steer_max, steer_max))
        ahead = float(ranges[self._ahead].min())
        speed = p.speed_per_metre * ahead * (1.0 - p.steer_slowdown * abs(steer) / steer_max)
        speed = float(np.clip(speed, self._scaler.speed_min, self._scaler.speed_max))
        return steer, speed


def _longest_run(mask: NDArray[np.bool_]) -> tuple[int, int]:
    """``(start, end)`` of the longest run of True in ``mask``; ``(0, 0)`` if there is none."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    if edges.size == 0:
        return 0, 0
    starts, ends = edges[0::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])
