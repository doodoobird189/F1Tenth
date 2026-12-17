"""Tests for the classical baselines' decision logic."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from f1tenth_rl.controllers import (
    Controller,
    FollowTheGap,
    FollowTheGapParams,
    PurePursuit,
    PurePursuitParams,
)
from f1tenth_rl.controllers.follow_the_gap import _longest_run  # pyright: ignore[reportPrivateUsage]
from f1tenth_rl.env.actions import ActionScaler
from f1tenth_rl.env.observation import ObservationSpec, lidar_block_angles

SCALER = ActionScaler(steer_max=0.4189, speed_min=1.0, speed_max=8.0)
SPEC = ObservationSpec(lidar_blocks=108, lidar_max_range=10.0, speed_max=8.0, yaw_rate_scale=4.0)


def ftg(**overrides: float) -> FollowTheGap:
    return FollowTheGap(FollowTheGapParams(**overrides), SCALER, SPEC)


def sector_ranges(controller: FollowTheGap, fn: Callable[[float], float]) -> np.ndarray:
    angles = lidar_block_angles(108)
    in_sector = np.abs(angles) <= controller.params.sector_half_angle
    return np.array([fn(a) for a in angles[in_sector]], dtype=np.float64)


def test_controllers_satisfy_protocol() -> None:
    controllers: list[Controller] = [
        ftg(),
        PurePursuit(PurePursuitParams(), SCALER, wheelbase=0.33),
    ]
    assert [c.name for c in controllers] == ["follow_the_gap", "pure_pursuit"]


def test_ftg_open_corridor_goes_straight_and_fast() -> None:
    c = ftg()
    # Walls 1.1 m either side: range to a wall at angle a is 1.1 / |sin a|.
    ranges = sector_ranges(c, lambda a: min(10.0, 1.1 / max(abs(math.sin(a)), 1e-6)))

    steer, speed = c.plan(ranges)

    # Not exactly 0: in a perfectly symmetric corridor the closest-point tie breaks to one side,
    # so the safety bubble blanks only that side and the gap shifts by a few degrees.
    assert abs(steer) < 0.1
    # The +/-10 degree "ahead" sector meets the corridor walls at ~7.2 m, capping the speed there.
    assert speed > 6.0


def test_ftg_steers_away_from_obstacle_ahead() -> None:
    c = ftg()
    # Open everywhere except an obstacle 2 m away, slightly right of centre.
    ranges = sector_ranges(c, lambda a: 2.0 if -0.3 < a < 0.05 else 10.0)

    steer, speed = c.plan(ranges)

    assert steer > 0.1  # turns left, away from the obstacle
    assert speed < 4.0  # slows: only 2 m free ahead


def test_ftg_without_any_gap_heads_for_farthest_return() -> None:
    c = ftg(gap_threshold=5.0)
    ranges = sector_ranges(c, lambda a: 3.0 if a > -0.8 else 4.5)  # nothing above threshold

    steer, _ = c.plan(ranges)

    assert steer < 0  # farthest returns are on the right


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        ([False, True, True, False, True], (1, 3)),
        ([True, True, True], (0, 3)),
        ([False, False], (0, 0)),
        ([True, False, True, True], (2, 4)),
    ],
)
def test_longest_run(mask: list[bool], expected: tuple[int, int]) -> None:
    assert _longest_run(np.array(mask)) == expected


def test_pure_pursuit_requires_reset() -> None:
    pp = PurePursuit(PurePursuitParams(), SCALER, wheelbase=0.33)
    with pytest.raises(RuntimeError, match="reset"):
        pp.act(np.zeros(114, dtype=np.float32), {"x": 0.0, "y": 0.0, "yaw": 0.0, "speed": 0.0})
