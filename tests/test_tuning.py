"""Tests for baseline construction, tuned-parameter files, and random-search tuning."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from f1tenth_rl.baselines import load_tuned_params, make_baseline
from f1tenth_rl.controllers import FollowTheGap, PurePursuit, PurePursuitParams
from f1tenth_rl.env import EnvConfig, RacingEnv
from f1tenth_rl.evaluation import EpisodeResult, EvalProtocol
from f1tenth_rl.tuning import SEARCH_SPACES, Range, Trial, TuningConfig, sample_candidates, tune

TRACK = "Catalunya"  # training track


def _result(outcome: str, lap: float | None) -> EpisodeResult:
    return EpisodeResult(
        controller="x", track=TRACK, start_index=0, spawn_s=0.0, outcome=outcome,  # type: ignore[arg-type]
        lap_time_s=lap, progress_m=0.0, track_length_m=1.0, elapsed_s=0.0, mean_speed=0.0,
        rms_lateral_m=0.0, mean_abs_steer_change=0.0, decisions=1,
    )  # fmt: skip


# ------------------------------------------------------------------ search space


def test_range_validation() -> None:
    with pytest.raises(ValidationError, match="below"):
        Range(low=2.0, high=1.0)
    with pytest.raises(ValidationError, match="positive"):
        Range(low=0.0, high=1.0, log=True)


def test_range_samples_stay_in_bounds() -> None:
    rng = np.random.default_rng(0)
    for r in (Range(low=0.5, high=2.0), Range(low=0.5, high=2.0, log=True)):
        samples = [r.sample(rng) for _ in range(500)]
        assert min(samples) >= 0.5 and max(samples) <= 2.0


@pytest.mark.parametrize("name", ["pure_pursuit", "follow_the_gap"])
def test_candidates_start_with_defaults_and_are_reproducible(name: str) -> None:
    a = sample_candidates(name, budget=5, seed=1)  # type: ignore[arg-type]
    b = sample_candidates(name, budget=5, seed=1)  # type: ignore[arg-type]
    c = sample_candidates(name, budget=5, seed=2)  # type: ignore[arg-type]

    assert a == b and a != c
    assert len(a) == 5
    space = SEARCH_SPACES[name]  # type: ignore[index]
    for cand in a[1:]:
        for key, r in space.items():
            assert r.low <= cand[key] <= r.high


def test_defaults_lie_inside_search_space() -> None:
    """Otherwise candidate 0 would be outside the region the search explores."""
    for name, space in SEARCH_SPACES.items():
        defaults = sample_candidates(name, budget=1, seed=0)[0]
        for key, r in space.items():
            assert r.low <= defaults[key] <= r.high, (name, key)


# ------------------------------------------------------------------ ranking


def test_ranking_prefers_completion_then_lap_time() -> None:
    reliable_slow = Trial(1, {}, (_result("completed", 80.0), _result("completed", 82.0)))
    fast_crashy = Trial(2, {}, (_result("completed", 55.0), _result("crashed", None)))
    reliable_fast = Trial(3, {}, (_result("completed", 70.0), _result("completed", 71.0)))
    nothing = Trial(4, {}, (_result("crashed", None), _result("timeout", None)))

    ranked = sorted([fast_crashy, nothing, reliable_slow, reliable_fast], key=Trial.sort_key)

    assert [t.index for t in ranked] == [3, 1, 2, 4]
    assert nothing.mean_lap_time_s == math.inf


# ------------------------------------------------------------------ baselines and files


def test_make_baseline_builds_validated_controllers() -> None:
    env = RacingEnv(EnvConfig(tracks=(TRACK,)))
    assert isinstance(make_baseline("pure_pursuit", {}, env), PurePursuit)
    assert isinstance(make_baseline("follow_the_gap", {"steer_gain": 1.5}, env), FollowTheGap)
    with pytest.raises(ValidationError):
        make_baseline("pure_pursuit", {"lookahead": 1.0}, env)  # misspelt key


def test_tuned_params_round_trip(tmp_path: Path) -> None:
    params = PurePursuitParams(lookahead_min=1.3).model_dump()
    (tmp_path / "pure_pursuit.yaml").write_text(yaml.safe_dump({"params": params}))

    assert load_tuned_params("pure_pursuit", tmp_path) == params


def test_missing_tuned_params_explain_how_to_create_them(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="f1tenth-rl tune pure_pursuit"):
        load_tuned_params("pure_pursuit", tmp_path)


# ------------------------------------------------------------------ end to end

TINY = TuningConfig(budget=2, seed=0, protocol=EvalProtocol(starts_per_track=1))


def test_tune_returns_sorted_trials_including_defaults() -> None:
    trials = tune("pure_pursuit", [TRACK], TINY)

    assert sorted(t.index for t in trials) == [0, 1]
    assert trials == sorted(trials, key=Trial.sort_key)
    assert all(len(t.results) == 1 for t in trials)


def test_parallel_tuning_matches_serial() -> None:
    serial = tune("follow_the_gap", [TRACK], TINY, workers=1)
    parallel = tune("follow_the_gap", [TRACK], TINY, workers=2)
    assert parallel == serial
