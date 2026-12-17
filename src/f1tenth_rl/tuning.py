"""Random-search tuning of the classical baselines on the validation tracks.

Fairness rules (docs/decisions/0003 and 0007):

- **Same budget for every baseline:** the same number of configurations, evaluated under the same
  protocol, on the validation tracks only.
- **Candidate 0 is always the default parameters,** so tuning can never end up worse than the
  defaults on validation.
- **Ranking is lexicographic:** highest completion rate first, then lowest mean lap time over
  completed laps. A reliable baseline beats a fast one that crashes.
"""

from __future__ import annotations

import math
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from f1tenth_rl.baselines import PARAM_MODELS, BaselineName, make_baseline
from f1tenth_rl.env.config import EnvConfig
from f1tenth_rl.env.racing_env import RacingEnv
from f1tenth_rl.evaluation.runner import (
    EpisodeResult,
    EvalProtocol,
    Summary,
    eval_env_config,
    evaluate,
    summarise,
)


class Range(BaseModel):
    """A uniform (or log-uniform) range for one parameter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    low: float
    high: float
    log: bool = False

    @model_validator(mode="after")
    def _check(self) -> Range:
        if self.low >= self.high:
            raise ValueError("low must be below high")
        if self.log and self.low <= 0:
            raise ValueError("log ranges need a positive low")
        return self

    def sample(self, rng: np.random.Generator) -> float:
        if self.log:
            return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return float(rng.uniform(self.low, self.high))


SEARCH_SPACES: dict[BaselineName, dict[str, Range]] = {
    "pure_pursuit": {
        "lookahead_min": Range(low=0.5, high=2.0),
        "lookahead_gain": Range(low=0.0, high=0.5),
        "max_lateral_accel": Range(low=3.0, high=9.0),
        "max_brake_decel": Range(low=3.0, high=9.0),
        "raceline_blend": Range(low=0.0, high=1.0),
    },
    "follow_the_gap": {
        "sector_half_angle": Range(low=math.radians(60), high=math.radians(120)),
        "bubble_radius": Range(low=0.2, high=1.2),
        "gap_threshold": Range(low=1.0, high=4.0),
        "centre_weight": Range(low=0.0, high=1.0),
        # Lower bound 0.2: with 0.5 the first search's winner sat on the boundary (0.53).
        "steer_gain": Range(low=0.2, high=2.0, log=True),
        # Lower bound = about one LiDAR block (blocks are 2.5 deg wide, centred at +/-1.25 deg):
        # the narrowest meaningful "straight ahead" sector. With 5 deg the winner hit the bound.
        "ahead_half_angle": Range(low=math.radians(1.5), high=math.radians(20)),
        "speed_per_metre": Range(low=0.6, high=2.0, log=True),
        "steer_slowdown": Range(low=0.0, high=0.8),
    },
}


class TuningConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    budget: int = Field(default=128, ge=1)
    """Configurations evaluated, including the default."""
    seed: int = 0
    protocol: EvalProtocol = Field(default_factory=lambda: EvalProtocol(starts_per_track=3))


@dataclass(frozen=True)
class Trial:
    index: int
    params: dict[str, Any]
    results: tuple[EpisodeResult, ...]

    @property
    def summary(self) -> Summary:
        return summarise(self.results)

    @property
    def completion_rate(self) -> float:
        return self.summary.completion_rate

    @property
    def mean_lap_time_s(self) -> float:
        """Mean over completed laps; ``inf`` if none completed."""
        return self.summary.mean_lap_time_s

    def sort_key(self) -> tuple[float, float, int]:
        return (*self.summary.rank_key(), self.index)


def sample_candidates(name: BaselineName, budget: int, seed: int) -> list[dict[str, Any]]:
    """``budget`` parameter sets: the defaults first, then seeded random samples."""
    model = PARAM_MODELS[name]
    candidates: list[dict[str, Any]] = [model().model_dump()]
    rng = np.random.default_rng(seed)
    space = SEARCH_SPACES[name]
    for _ in range(budget - 1):
        sampled = {key: r.sample(rng) for key, r in space.items()}
        candidates.append(model.model_validate(sampled).model_dump())
    return candidates


# --------------------------------------------------------------- parallel workers
# Each worker process builds one env in its initializer and reuses it for every trial.

_worker_env: RacingEnv | None = None
_worker_tracks: tuple[str, ...] = ()
_worker_protocol: EvalProtocol | None = None


def _init_worker(env_config: EnvConfig, protocol: EvalProtocol) -> None:
    global _worker_env, _worker_tracks, _worker_protocol  # per-process state
    _worker_env = RacingEnv(env_config)
    _worker_tracks = env_config.tracks
    _worker_protocol = protocol


def _run_trial(task: tuple[BaselineName, int, dict[str, Any]]) -> Trial:
    name, index, params = task
    assert _worker_env is not None and _worker_protocol is not None, "worker not initialised"
    controller = make_baseline(name, params, _worker_env)
    results = evaluate(controller, _worker_env, _worker_tracks, _worker_protocol)
    return Trial(index=index, params=params, results=tuple(results))


def tune(
    name: BaselineName,
    tracks: Sequence[str],
    config: TuningConfig,
    base_env_config: EnvConfig | None = None,
    workers: int = 1,
) -> list[Trial]:
    """Evaluate every candidate on ``tracks`` and return trials, best first.

    Pass the validation tracks; this function does not decide which split it tunes on, so tests
    can use a training track.
    """
    base = base_env_config or EnvConfig(tracks=tuple(tracks))
    env_config = eval_env_config(base, tracks, config.protocol)
    tasks: list[tuple[BaselineName, int, dict[str, Any]]] = [
        (name, i, params)
        for i, params in enumerate(sample_candidates(name, config.budget, config.seed))
    ]
    if workers <= 1:
        _init_worker(env_config, config.protocol)
        trials = [_run_trial(t) for t in tasks]
    else:
        # "spawn": fresh interpreters, no inherited state from the parent process.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(env_config, config.protocol),
        ) as pool:
            trials = list(pool.map(_run_trial, tasks))
    return sorted(trials, key=Trial.sort_key)
