"""Build the policy observation from onboard measurements only.

``build_observation`` is a pure function of what a real car measures (LiDAR, wheel speed, IMU
yaw rate) and the actions it sent. Training, evaluation and a future ROS2 node must all call
this same function: one implementation means no mismatch between training and deployment
(v1 had three slightly different versions).

Layout (with the default 108 LiDAR blocks, 114 values)::

    [0 : B)      LiDAR, min-pooled to B blocks, clipped and scaled to [0, 1]
    [B]          longitudinal speed / speed_max, clipped to [-1, 1]
    [B + 1]      yaw rate / yaw_rate_scale, clipped to [-1, 1]
    [B + 2 : 4)  previous action (steer, speed) in [-1, 1]
    [B + 4 : 6)  action before that (steer, speed) in [-1, 1]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

LIDAR_BEAMS = 1080
"""Beams per scan, ordered right to left."""
LIDAR_FOV_RAD = 4.7
"""Field of view; beam ``i`` points at ``-FOV/2 + i * FOV / (BEAMS - 1)`` (0 = straight ahead)."""

NUM_DYNAMICS = 2
NUM_ACTION_HISTORY = 4


def lidar_block_angles(blocks: int) -> NDArray[np.float64]:
    """Mean beam angle of each min-pooled block, in radians (negative = right)."""
    if LIDAR_BEAMS % blocks != 0:
        raise ValueError(f"blocks must divide {LIDAR_BEAMS}")
    beams = -LIDAR_FOV_RAD / 2 + np.arange(LIDAR_BEAMS) * LIDAR_FOV_RAD / (LIDAR_BEAMS - 1)
    return beams.reshape(blocks, -1).mean(axis=1)


@dataclass(frozen=True)
class ObservationSpec:
    """Parameters of the observation; build it from an ``EnvConfig``."""

    lidar_blocks: int
    lidar_max_range: float
    speed_max: float
    yaw_rate_scale: float

    @property
    def dim(self) -> int:
        return self.lidar_blocks + NUM_DYNAMICS + NUM_ACTION_HISTORY

    def bounds(self) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Lower and upper bounds of every observation element."""
        low = np.full(self.dim, -1.0, dtype=np.float32)
        low[: self.lidar_blocks] = 0.0
        high = np.ones(self.dim, dtype=np.float32)
        return low, high


def downsample_scan(
    scan: NDArray[np.floating], blocks: int, max_range: float
) -> NDArray[np.float64]:
    """Min-pool a scan into ``blocks`` equal sectors, after cleaning invalid readings.

    The minimum (not a subsample) keeps the nearest obstacle in each sector, so a thin obstacle
    can never fall between kept beams. NaN or inf readings (a real LiDAR reports inf for "no
    return") become ``max_range``, and negative readings become 0.

    Raises:
        ValueError: if the scan length is not divisible by ``blocks``.
    """
    s = np.asarray(scan, dtype=np.float64)
    if s.ndim != 1 or s.size % blocks != 0:
        raise ValueError(f"scan of shape {s.shape} cannot be split into {blocks} blocks")
    s = np.where(np.isfinite(s), s, max_range)
    s = np.clip(s, 0.0, max_range)
    return s.reshape(blocks, -1).min(axis=1)


def build_observation(
    scan: NDArray[np.floating],
    speed: float,
    yaw_rate: float,
    prev_action: NDArray[np.floating],
    prev_prev_action: NDArray[np.floating],
    spec: ObservationSpec,
) -> NDArray[np.float32]:
    """Assemble the normalised observation vector. See the module docstring for the layout."""
    lidar = downsample_scan(scan, spec.lidar_blocks, spec.lidar_max_range) / spec.lidar_max_range
    dynamics = np.clip([speed / spec.speed_max, yaw_rate / spec.yaw_rate_scale], -1.0, 1.0)
    actions = np.clip(np.concatenate([prev_action, prev_prev_action]), -1.0, 1.0)
    obs = np.concatenate([lidar, dynamics, actions]).astype(np.float32)
    if obs.shape != (spec.dim,):
        raise ValueError(f"observation has shape {obs.shape}, expected ({spec.dim},)")
    return obs
