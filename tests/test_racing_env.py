"""Integration tests: RacingEnv on the real simulator and real tracks."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from f1tenth_rl.env import EnvConfig, RacingEnv
from f1tenth_rl.track_files import TrackDataError, get_track

TRACK = "Catalunya"  # a training track: development never touches test tracks


@pytest.fixture(scope="module", autouse=True)
def _tracks_present() -> None:
    try:
        get_track(TRACK)
    except TrackDataError as exc:
        pytest.fail(f"{exc}\nDownload the tracks with: python -m f1tenth_rl.track_files")


def make_env(**overrides: object) -> RacingEnv:
    kwargs: dict[str, object] = {"tracks": (TRACK,), **overrides}
    return RacingEnv(EnvConfig.model_validate(kwargs))


def follow_centerline(
    env: RacingEnv, info: dict[str, object], speed: float, lookahead_m: float = 1.5
) -> np.ndarray:
    """Test-only controller: steer towards a point ahead on the centre line.

    Reads the pose from the latest ``info``. It uses privileged track knowledge, which is fine
    for exercising the env; it is not a baseline.
    """
    cl = env.centerline
    x, y, yaw = float(info["x"]), float(info["y"]), float(info["yaw"])  # type: ignore[arg-type]
    proj = cl.project(x, y)
    tx, ty, _ = cl.pose_at(proj.s + lookahead_m)
    heading_error = math.atan2(ty - y, tx - x) - yaw
    heading_error = (heading_error + math.pi) % (2 * math.pi) - math.pi
    steer = float(np.clip(2.0 * heading_error, -0.4189, 0.4189))
    return env.action_scaler.from_controls(steer, speed)


def run_until_done(
    env: RacingEnv,
    info: dict[str, Any],
    policy: Callable[[dict[str, Any]], np.ndarray],
    max_steps: int,
) -> tuple[float, bool, bool, dict[str, Any]]:
    """Step until the episode ends or ``max_steps``; return the last (reward, term, trunc, info)."""
    reward, terminated, truncated = 0.0, False, False
    for _ in range(max_steps):
        _, reward, terminated, truncated, info = env.step(policy(info))
        if terminated or truncated:
            break
    return reward, terminated, truncated, info


@pytest.fixture(scope="module")
def env() -> RacingEnv:
    return make_env()


def test_passes_gymnasium_env_checker(env: RacingEnv) -> None:
    check_env(env, skip_render_check=True)


def test_observation_is_inside_declared_space(env: RacingEnv) -> None:
    obs, _ = env.reset(seed=1)
    for _ in range(20):
        assert env.observation_space.contains(obs)
        obs, *_ = env.step(np.array([0.0, 0.5], dtype=np.float32))


def test_seeded_reset_is_reproducible(env: RacingEnv) -> None:
    def rollout(seed: int) -> tuple[np.ndarray, list[float]]:
        obs, _ = env.reset(seed=seed)
        rewards = []
        for _ in range(30):
            obs, reward, *_ = env.step(np.array([0.05, 0.2], dtype=np.float32))
            rewards.append(reward)
        return obs, rewards

    obs_a, rewards_a = rollout(7)
    obs_b, rewards_b = rollout(7)
    obs_c, _ = rollout(8)

    np.testing.assert_array_equal(obs_a, obs_b)
    assert rewards_a == rewards_b
    assert not np.array_equal(obs_a, obs_c)


def test_random_spawns_lie_on_track(env: RacingEnv) -> None:
    for seed in range(30):
        _, info = env.reset(seed=seed)
        assert abs(info["lateral_offset"]) <= 0.3 + 1e-6
        assert 0.0 <= info["spawn_s"] < env.centerline.length


def test_driving_forward_earns_positive_reward(env: RacingEnv) -> None:
    _, info = env.reset(options={"s": 10.0})
    total = 0.0
    for _ in range(40):  # 2 s
        _, reward, terminated, truncated, info = env.step(follow_centerline(env, info, speed=5.0))
        total += reward
        assert not (terminated or truncated)
    assert total > 0
    assert info["progress_m"] > 3.0


def test_driving_the_wrong_way_earns_negative_reward(env: RacingEnv) -> None:
    env.reset(options={"s": 60.0, "yaw_offset": math.pi})
    rewards = [env.step(np.array([0.0, -1.0], dtype=np.float32))[1] for _ in range(20)]
    assert sum(rewards) < 0


def test_crash_terminates_with_penalty() -> None:
    env = make_env()
    _, info = env.reset(options={"s": 60.0, "yaw_offset": math.pi / 2})  # facing the left wall

    reward, terminated, truncated, info = run_until_done(
        env, info, lambda _: np.array([0.0, 1.0], dtype=np.float32), max_steps=100
    )

    assert terminated and not truncated
    assert info["crashed"]
    assert info["reward_terms"]["crash"] == -10.0
    assert reward < -9.0


def test_crash_stops_mid_repeat() -> None:
    env = make_env(action_repeat=100)  # 1 s per decision: the crash must land inside one
    env.reset(options={"s": 60.0, "yaw_offset": math.pi / 2})

    _, _, terminated, _, info = env.step(np.array([0.0, 1.0], dtype=np.float32))

    assert terminated
    assert info["elapsed_s"] < 1.0  # stopped at the crash, not after the full second


def test_time_limit_truncates_without_penalty() -> None:
    env = make_env(max_episode_steps=5)
    _, info = env.reset(options={"s": 10.0})

    results = []
    for _ in range(5):
        result = env.step(follow_centerline(env, info, speed=3.0))
        info = result[4]
        results.append(result)

    assert [r[3] for r in results] == [False] * 4 + [True]
    assert not any(r[2] for r in results)
    assert all(r[4]["reward_terms"]["crash"] == 0.0 for r in results)


def test_full_lap_truncates_with_lap_time() -> None:
    env = make_env(max_laps=1, max_episode_steps=4000)
    s0 = 100.0
    _, info = env.reset(options={"s": s0})

    _, terminated, truncated, info = run_until_done(
        env, info, lambda i: follow_centerline(env, i, speed=4.0), max_steps=4000
    )

    assert truncated and not terminated, "the centre-line follower should finish a clean lap"
    assert info["laps"] == 1
    length = env.centerline.length
    assert info["progress_m"] == pytest.approx(length, abs=0.1)
    # Average speed must be plausible for a 4 m/s target from a standing start.
    assert 3.0 < length / info["lap_time_s"] < 4.1
    assert info["elapsed_s"] == pytest.approx(info["lap_time_s"])


def test_multi_track_pool_samples_both_tracks() -> None:
    env = make_env(tracks=("Catalunya", "Monza"))
    seen = {env.reset(seed=seed)[1]["track"] for seed in range(12)}
    assert seen == {"Catalunya", "Monza"}


def test_invalid_reset_options_are_rejected(env: RacingEnv) -> None:
    with pytest.raises(ValueError, match="Unknown reset options"):
        env.reset(options={"start": 3.0})
    with pytest.raises(ValueError, match="not in this env's pool"):
        env.reset(options={"track": "Spa"})
    with pytest.raises(ValueError, match="leaves the track"):
        env.reset(options={"s": 10.0, "lateral_offset": 1.5})


def test_step_before_reset_raises() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        make_env().step(np.zeros(2, dtype=np.float32))
