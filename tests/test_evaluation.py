"""Tests for the evaluation runner (on a training track; test tracks are never used here)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from f1tenth_rl.controllers import FollowTheGap, FollowTheGapParams, PurePursuit, PurePursuitParams
from f1tenth_rl.controllers.base import Action, Obs
from f1tenth_rl.env import EnvConfig, RacingEnv
from f1tenth_rl.env.observation import ObservationSpec
from f1tenth_rl.evaluation import EvalProtocol, eval_env_config, evaluate, run_episode, start_poses

TRACK = "Catalunya"
PROTOCOL = EvalProtocol(starts_per_track=2, seed=3)


class WallSeeker:
    """Steers hard left at full speed: crashes quickly."""

    name = "wall_seeker"

    def reset(self, track: str) -> None:
        pass

    def act(self, obs: Obs, info: Mapping[str, Any]) -> Action:
        return np.array([1.0, 1.0], dtype=np.float32)


@pytest.fixture(scope="module")
def env() -> RacingEnv:
    return RacingEnv(eval_env_config(EnvConfig(tracks=(TRACK,)), [TRACK], PROTOCOL))


def test_eval_config_stops_after_one_lap_with_generous_limit() -> None:
    cfg = eval_env_config(EnvConfig(tracks=("Monza",)), ["Catalunya"], EvalProtocol())
    assert cfg.tracks == ("Catalunya",)
    assert cfg.max_laps == 1
    assert cfg.max_episode_steps * cfg.decision_dt >= 200.0


def test_start_poses_are_reproducible_and_stratified(env: RacingEnv) -> None:
    protocol = EvalProtocol(starts_per_track=5, seed=11)
    a = start_poses(env, [TRACK], protocol)
    b = start_poses(env, [TRACK], protocol)
    other_seed = start_poses(env, [TRACK], protocol.model_copy(update={"seed": 12}))

    assert a == b
    assert a != other_seed
    length = env.track_length(TRACK)
    for i, pose in enumerate(a):  # one start in each fifth of the lap
        assert i * length / 5 <= pose.s < (i + 1) * length / 5
        assert abs(pose.lateral_offset) <= protocol.lateral_noise_m


def test_run_episode_requires_eval_env() -> None:
    train_env = RacingEnv(EnvConfig(tracks=(TRACK,)))
    pose = start_poses(train_env, [TRACK], PROTOCOL)[0]
    with pytest.raises(ValueError, match="one lap"):
        run_episode(train_env, WallSeeker(), pose)


def test_crashing_controller_is_reported_as_crashed(env: RacingEnv) -> None:
    result = run_episode(env, WallSeeker(), start_poses(env, [TRACK], PROTOCOL)[0])

    assert result.outcome == "crashed"
    assert result.lap_time_s is None
    assert result.progress_m < 20.0


def test_short_time_limit_is_reported_as_timeout() -> None:
    protocol = EvalProtocol(starts_per_track=1, time_limit_s=2.0)
    env = RacingEnv(eval_env_config(EnvConfig(tracks=(TRACK,)), [TRACK], protocol))
    spec = ObservationSpec(
        lidar_blocks=108, lidar_max_range=10.0, speed_max=8.0, yaw_rate_scale=4.0
    )
    ftg = FollowTheGap(FollowTheGapParams(), env.action_scaler, spec)

    (result,) = evaluate(ftg, env, [TRACK], protocol)

    assert result.outcome == "timeout"
    assert result.elapsed_s == pytest.approx(2.0, abs=0.06)


def test_pure_pursuit_completes_laps_with_measured_metrics(env: RacingEnv) -> None:
    pp = PurePursuit(PurePursuitParams(), env.action_scaler, wheelbase=0.33)

    results = evaluate(pp, env, [TRACK], PROTOCOL)

    assert [r.outcome for r in results] == ["completed", "completed"]
    for r in results:
        assert r.lap_time_s is not None
        assert r.progress_m == pytest.approx(r.track_length_m, abs=0.5)
        # Average speed over the lap is consistent with the measured lap time (standing start).
        assert r.track_length_m / r.lap_time_s == pytest.approx(r.mean_speed, rel=0.1)
        assert r.rms_lateral_m < 0.5


def test_results_are_identical_on_rerun(env: RacingEnv) -> None:
    pp = PurePursuit(PurePursuitParams(), env.action_scaler, wheelbase=0.33)
    assert evaluate(pp, env, [TRACK], PROTOCOL) == evaluate(pp, env, [TRACK], PROTOCOL)
