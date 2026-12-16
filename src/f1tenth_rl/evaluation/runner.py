"""Run controllers on tracks under a fixed, reproducible evaluation protocol.

Every controller is evaluated from the *same* start poses with the *same* simulator noise seeds
(common random numbers), so differences between controllers are paired comparisons and are not
inflated by luck in where each one happened to start.

Metrics come from the simulator state (measured speed, pose), never from commanded actions.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from f1tenth_rl.controllers.base import Controller
from f1tenth_rl.env.config import EnvConfig
from f1tenth_rl.env.racing_env import RacingEnv

Outcome = Literal["completed", "crashed", "timeout"]


class EvalProtocol(BaseModel):
    """How evaluation episodes are generated. Fixed per experiment; recorded with results."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    starts_per_track: int = Field(default=10, ge=1)
    """Episodes per track, from start positions spread evenly around the lap (with jitter)."""
    lateral_noise_m: float = Field(default=0.1, ge=0)
    yaw_noise_rad: float = Field(default=0.05, ge=0)
    time_limit_s: float = Field(default=200.0, gt=0)
    """Generous enough for one lap of the longest track at low speed."""
    seed: int = 0


@dataclass(frozen=True)
class StartPose:
    track: str
    index: int
    s: float
    lateral_offset: float
    yaw_offset: float
    env_seed: int
    """Seeds the env (LiDAR noise) so every controller sees identical noise from this start."""


@dataclass(frozen=True)
class EpisodeResult:
    """Outcome and metrics of one evaluation episode (one lap attempt)."""

    controller: str
    track: str
    start_index: int
    spawn_s: float
    outcome: Outcome
    lap_time_s: float | None
    """Seconds from a standing start to completing one lap; ``None`` unless completed."""
    progress_m: float
    track_length_m: float
    elapsed_s: float
    mean_speed: float
    """Time-averaged measured speed, m/s."""
    rms_lateral_m: float
    """RMS distance from the centre line, metres."""
    mean_abs_steer_change: float
    """Mean |change in normalised steering action| per decision: lower is smoother."""
    decisions: int


@dataclass(frozen=True)
class Summary:
    """Aggregate of a set of episodes, with the ranking rule used for tuning and selection."""

    completion_rate: float
    mean_lap_time_s: float
    """Mean over completed laps; ``inf`` if none completed."""
    episodes: int

    def rank_key(self) -> tuple[float, float]:
        """Sort ascending for best first: highest completion rate, then lowest lap time."""
        return (-self.completion_rate, self.mean_lap_time_s)


def summarise(results: Sequence[EpisodeResult]) -> Summary:
    if not results:
        raise ValueError("cannot summarise zero episodes")
    times = [r.lap_time_s for r in results if r.lap_time_s is not None]
    return Summary(
        completion_rate=sum(r.outcome == "completed" for r in results) / len(results),
        mean_lap_time_s=float(np.mean(times)) if times else math.inf,
        episodes=len(results),
    )


def eval_env_config(base: EnvConfig, tracks: Iterable[str], protocol: EvalProtocol) -> EnvConfig:
    """``base`` adapted for evaluation: given tracks, stop after one lap, generous time limit."""
    return base.model_copy(
        update={
            "tracks": tuple(tracks),
            "max_laps": 1,
            "max_episode_steps": math.ceil(protocol.time_limit_s / base.decision_dt),
        }
    )


def start_poses(env: RacingEnv, tracks: Iterable[str], protocol: EvalProtocol) -> list[StartPose]:
    """Deterministic start poses: stratified around each lap, with small pose noise.

    Depends only on ``(protocol.seed, track name)``, never on the controller or call order.
    """
    poses: list[StartPose] = []
    n = protocol.starts_per_track
    for track in tracks:
        length = env.track_length(track)
        rng = np.random.default_rng([protocol.seed, zlib.crc32(track.encode())])
        for i in range(n):
            s = (i + float(rng.uniform())) * length / n  # one start per 1/n of the lap
            poses.append(
                StartPose(
                    track=track,
                    index=i,
                    s=s,
                    lateral_offset=float(rng.uniform(-1, 1)) * protocol.lateral_noise_m,
                    yaw_offset=float(rng.uniform(-1, 1)) * protocol.yaw_noise_rad,
                    env_seed=int(rng.integers(2**31)),
                )
            )
    return poses


def run_episode(env: RacingEnv, controller: Controller, start: StartPose) -> EpisodeResult:
    """Attempt one lap from ``start``; requires an env built with :func:`eval_env_config`."""
    if env.config.max_laps != 1:
        raise ValueError("Evaluation env must stop after one lap (use eval_env_config)")
    obs, info = env.reset(
        seed=start.env_seed,
        options={
            "track": start.track,
            "s": start.s,
            "lateral_offset": start.lateral_offset,
            "yaw_offset": start.yaw_offset,
        },
    )
    controller.reset(start.track)

    speeds: list[float] = []
    laterals: list[float] = []
    steer_changes: list[float] = []
    prev_steer = 0.0
    terminated = truncated = False
    last: Mapping[str, Any] = info
    decisions = 0
    while not (terminated or truncated):
        action = controller.act(obs, last)
        obs, _, terminated, truncated, last = env.step(action)
        decisions += 1
        steer = float(np.clip(action[0], -1.0, 1.0))
        steer_changes.append(abs(steer - prev_steer))
        prev_steer = steer
        speeds.append(float(last["speed"]))
        laterals.append(float(last["lateral_offset"]))

    outcome: Outcome
    if terminated:
        outcome = "crashed"
    elif last["laps"] >= 1:
        outcome = "completed"
    else:
        outcome = "timeout"
    return EpisodeResult(
        controller=controller.name,
        track=start.track,
        start_index=start.index,
        spawn_s=start.s,
        outcome=outcome,
        lap_time_s=last["lap_time_s"] if outcome == "completed" else None,
        progress_m=float(last["progress_m"]),
        track_length_m=env.track_length(start.track),
        elapsed_s=float(last["elapsed_s"]),
        mean_speed=float(np.mean(speeds)),
        rms_lateral_m=float(np.sqrt(np.mean(np.square(laterals)))),
        mean_abs_steer_change=float(np.mean(steer_changes)),
        decisions=decisions,
    )


def evaluate(
    controller: Controller, env: RacingEnv, tracks: Iterable[str], protocol: EvalProtocol
) -> list[EpisodeResult]:
    """Run ``controller`` from every protocol start pose on ``tracks``."""
    return [run_episode(env, controller, start) for start in start_poses(env, tracks, protocol)]
