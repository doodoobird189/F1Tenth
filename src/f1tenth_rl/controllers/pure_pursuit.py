"""Pure Pursuit on the race line: the map-based reference controller.

It knows the map, the optimised race line (pulled towards the centre line by ``raceline_blend``
for a safety margin) and the car's exact pose, none of which the RL agents or Follow-the-Gap
have. Target speeds come from the curvature of the line it actually follows, limited by
``max_lateral_accel`` and ``max_brake_decel``. It is reported as a reference for what a
map-based controller achieves, not as a like-for-like competitor (docs/decisions/0003).

Steering is the classic pure-pursuit law: aim at a point ``L_d`` metres ahead on the race line,
``delta = atan(2 * wheelbase * sin(alpha) / L_d)``, where ``alpha`` is the angle to that point.
The lookahead grows with speed, ``L_d = lookahead_min + lookahead_gain * v``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from f1tenth_rl.controllers.base import Action, Obs
from f1tenth_rl.env.actions import ActionScaler
from f1tenth_rl.raceline import RaceLine, curvature_speed_profile
from f1tenth_rl.track import Centerline
from f1tenth_rl.track_files import get_track

_SEARCH_WINDOW_M = 3.0
_SPEED_PREVIEW_SAMPLES = 6


class PurePursuitParams(BaseModel):
    """Tunable parameters (tuned on validation tracks only).

    Defaults are a safe starting point found on training tracks (centre line, gentle limits);
    the tuned values live in the results, not here.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lookahead_min: float = Field(default=1.0, gt=0)
    """Lookahead distance at standstill, metres."""
    lookahead_gain: float = Field(default=0.3, ge=0)
    """Extra lookahead per m/s of speed, seconds."""
    max_lateral_accel: float = Field(default=4.0, gt=0)
    """Cornering limit for the speed profile, m/s^2 (tyre grip is about 10 m/s^2)."""
    max_brake_decel: float = Field(default=4.0, gt=0)
    """Braking limit for the speed profile, m/s^2."""
    raceline_blend: float = Field(default=0.0, ge=0, le=1)
    """How far to follow the race line's offset from the centre line: 0 = centre line,
    1 = full race line. The published race lines leave ~0.1 m to the walls for this car."""


class PurePursuit:
    """Follows the race line of the current track using the true pose from ``info``."""

    def __init__(
        self,
        params: PurePursuitParams,
        scaler: ActionScaler,
        wheelbase: float,
        tracks_root: Path | None = None,
    ) -> None:
        self.params = params
        self._scaler = scaler
        self._wheelbase = wheelbase
        self._tracks_root = tracks_root
        self._racelines: dict[str, RaceLine] = {}
        self._raceline: RaceLine | None = None
        self._segment: int | None = None

    @property
    def name(self) -> str:
        return "pure_pursuit"

    def reset(self, track: str) -> None:
        if track not in self._racelines:
            files = get_track(track, self._tracks_root)
            raceline = RaceLine.from_csv(files.raceline)
            centerline = Centerline.from_csv(files.centerline)
            blended = raceline.blended_toward(centerline, self.params.raceline_blend)
            speeds = curvature_speed_profile(
                blended.path,
                max_lateral_accel=self.params.max_lateral_accel,
                max_brake_decel=self.params.max_brake_decel,
                speed_max=self._scaler.speed_max,
            )
            self._racelines[track] = RaceLine(path=blended.path, speeds=speeds)
        self._raceline = self._racelines[track]
        self._segment = None  # first act() does a global search

    def act(self, obs: Obs, info: Mapping[str, Any]) -> Action:
        if self._raceline is None:
            raise RuntimeError("reset() must be called before act()")
        path = self._raceline.path
        x, y, yaw = float(info["x"]), float(info["y"]), float(info["yaw"])
        speed = max(float(info["speed"]), 0.0)

        window = None if self._segment is None else path.window(self._segment, _SEARCH_WINDOW_M)
        proj = path.project(x, y, window)
        self._segment = proj.segment

        lookahead = self.params.lookahead_min + self.params.lookahead_gain * speed
        tx, ty, _ = path.pose_at(proj.s + lookahead)
        alpha = math.atan2(ty - y, tx - x) - yaw
        steer = math.atan2(2.0 * self._wheelbase * math.sin(alpha), lookahead)

        # Preview: aim for the lowest profile speed over the lookahead stretch. The simulator's
        # speed controller brakes very hard on any shortfall (19 m/s^2 per m/s, capped at
        # 9.5 m/s^2), which spins the car mid-corner; slowing early keeps braking gentle.
        preview = np.linspace(proj.s, proj.s + lookahead, _SPEED_PREVIEW_SAMPLES)
        target_speed = min(self._raceline.speed_at(float(si)) for si in preview)
        return self._scaler.from_controls(steer, target_speed)
