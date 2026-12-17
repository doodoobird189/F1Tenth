"""Unit tests for the pure pieces of the environment: config, actions, observation, reward."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from f1tenth_rl.env.actions import ActionScaler
from f1tenth_rl.env.config import EnvConfig
from f1tenth_rl.env.observation import ObservationSpec, build_observation, downsample_scan
from f1tenth_rl.env.reward import compute_reward, episode_end

# ------------------------------------------------------------------ config


def test_config_defaults_match_decision_0004() -> None:
    cfg = EnvConfig(tracks=("Spielberg",))

    assert cfg.decision_dt == pytest.approx(0.05)  # 20 Hz
    assert (cfg.speed_min, cfg.speed_max) == (1.0, 8.0)
    assert cfg.lidar_blocks == 108


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"speed_min": 8.0, "speed_max": 8.0}, "speed_min must be below"),
        ({"speed_max": 25.0}, "v_max"),
        ({"lidar_blocks": 100}, "divide 1080"),
        ({"tracks": ("Spa", "Spa")}, "duplicates"),
        ({"tracks": ()}, "at least 1"),
        ({"action_repeat": 0}, "greater than or equal"),
        ({"crash_penaltyy": 5.0}, "Extra inputs"),
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, object], message: str) -> None:
    kwargs: dict[str, object] = {"tracks": ("Spielberg",), **overrides}
    with pytest.raises(ValidationError, match=message):
        EnvConfig.model_validate(kwargs)


def test_config_is_immutable() -> None:
    cfg = EnvConfig(tracks=("Spielberg",))
    with pytest.raises(ValidationError):
        cfg.speed_max = 10.0  # type: ignore[misc]


# ------------------------------------------------------------------ actions

SCALER = ActionScaler(steer_max=0.4189, speed_min=1.0, speed_max=8.0)


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ([-1.0, -1.0], (-0.4189, 1.0)),
        ([1.0, 1.0], (0.4189, 8.0)),
        ([0.0, 0.0], (0.0, 4.5)),
        ([3.0, -7.0], (0.4189, 1.0)),  # out of range is clipped
    ],
)
def test_action_maps_to_physical_limits(action: list[float], expected: tuple[float, float]) -> None:
    assert SCALER.to_controls(np.array(action)) == pytest.approx(expected)


def test_action_round_trip() -> None:
    for steer, speed in [(-0.3, 1.5), (0.0, 4.5), (0.41, 7.9)]:
        assert SCALER.to_controls(SCALER.from_controls(steer, speed)) == pytest.approx(
            (steer, speed), abs=1e-6
        )


@pytest.mark.parametrize("bad", [np.array([np.nan, 0.0]), np.array([0.0, np.inf]), np.zeros(3)])
def test_invalid_action_raises(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"non-finite|shape"):
        SCALER.to_controls(bad)


# ------------------------------------------------------------------ observation

SPEC = ObservationSpec(lidar_blocks=108, lidar_max_range=10.0, speed_max=8.0, yaw_rate_scale=4.0)


def test_min_pooling_keeps_a_single_close_beam() -> None:
    scan = np.full(1080, 20.0)
    scan[517] = 0.8  # one thin obstacle: a plain every-10th subsample would miss it

    pooled = downsample_scan(scan, 108, max_range=10.0)

    assert pooled[51] == pytest.approx(0.8)
    assert np.all(np.delete(pooled, 51) == 10.0)


def test_invalid_readings_are_cleaned() -> None:
    scan = np.full(1080, 5.0)
    scan[:10] = np.inf
    scan[10:20] = np.nan
    scan[20:30] = -1.0

    pooled = downsample_scan(scan, 108, max_range=10.0)

    assert pooled[0] == 10.0
    assert pooled[1] == 10.0
    assert pooled[2] == 0.0


def test_observation_layout_and_range() -> None:
    scan = np.linspace(0.1, 30.0, 1080)
    obs = build_observation(
        scan,
        speed=12.0,  # above speed_max: clipped to 1
        yaw_rate=-2.0,
        prev_action=np.array([0.5, -0.25]),
        prev_prev_action=np.array([-1.0, 1.0]),
        spec=SPEC,
    )

    assert obs.shape == (114,) and obs.dtype == np.float32
    low, high = SPEC.bounds()
    assert np.all(obs >= low) and np.all(obs <= high)
    assert obs[108] == pytest.approx(1.0)
    assert obs[109] == pytest.approx(-0.5)
    assert obs[110:] == pytest.approx([0.5, -0.25, -1.0, 1.0])


# ------------------------------------------------------------------ reward

REWARD_KW = {"max_progress_per_decision": 0.4, "steer_rate_weight": 0.1, "crash_penalty": 10.0}


def test_full_speed_progress_earns_about_one_per_decision() -> None:
    terms = compute_reward(0.4, steer_change=0.0, crashed=False, **REWARD_KW)
    assert terms.total == pytest.approx(1.0)


def test_backwards_progress_is_negative() -> None:
    terms = compute_reward(-0.2, steer_change=0.0, crashed=False, **REWARD_KW)
    assert terms.progress == pytest.approx(-0.5)


def test_steering_change_is_penalised_quadratically() -> None:
    small = compute_reward(0.0, steer_change=0.5, crashed=False, **REWARD_KW)
    large = compute_reward(0.0, steer_change=1.0, crashed=False, **REWARD_KW)
    assert small.steer_rate == pytest.approx(-0.025)
    assert large.steer_rate == pytest.approx(4 * small.steer_rate)


def test_crash_adds_penalty_once() -> None:
    terms = compute_reward(0.1, steer_change=0.0, crashed=True, **REWARD_KW)
    assert terms.crash == -10.0
    assert terms.total == pytest.approx(0.25 - 10.0)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"crashed": True, "steps": 1000, "laps": 1}, (True, False)),  # crash beats time limit
        ({"crashed": False, "steps": 1000, "laps": 0}, (False, True)),  # time limit
        ({"crashed": False, "steps": 10, "laps": 1}, (False, True)),  # lap target met
        ({"crashed": False, "steps": 10, "laps": 0}, (False, False)),
    ],
)
def test_only_crashes_terminate(kwargs: dict[str, object], expected: tuple[bool, bool]) -> None:
    assert episode_end(max_steps=1000, max_laps=1, **kwargs) == expected  # type: ignore[arg-type]


def test_no_lap_target_means_laps_never_truncate() -> None:
    assert episode_end(crashed=False, steps=5, laps=3, max_steps=1000, max_laps=None) == (
        False,
        False,
    )
