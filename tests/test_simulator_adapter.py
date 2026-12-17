"""Regression tests: several simulators in one process must not share LiDAR maps.

The vendored ``RaceCar.scan_simulator`` is a class attribute, so before the fix a validation env
loading its track silently changed the training env's LiDAR (by up to ~29 m per beam).
"""

from __future__ import annotations

import numpy as np

from f1tenth_rl.env import EnvConfig, RacingEnv
from f1tenth_rl.env.config import VehicleParams
from f1tenth_rl.env.simulator import _MAP_CACHE, SimulatorAdapter  # pyright: ignore[reportPrivateUsage]
from f1tenth_rl.track import Centerline
from f1tenth_rl.track_files import get_track

TRACK_A, TRACK_B = "Catalunya", "Monza"  # training tracks


def test_adapter_keeps_its_own_map_when_another_adapter_loads_a_different_one() -> None:
    a_files, b_files = get_track(TRACK_A), get_track(TRACK_B)
    x, y, yaw = Centerline.from_csv(a_files.centerline).pose_at(50.0)

    alone = SimulatorAdapter(VehicleParams(), 0.01)
    alone.load_map(a_files)
    alone.reseed_scan_noise(1)
    expected = alone.reset(x, y, yaw).scan

    a = SimulatorAdapter(VehicleParams(), 0.01)
    a.load_map(a_files)
    b = SimulatorAdapter(VehicleParams(), 0.01)
    b.load_map(b_files)
    b.reset(0.0, 0.0, 0.0)  # b now drives on its map, which used to replace a's
    a.reseed_scan_noise(1)

    np.testing.assert_array_equal(a.reset(x, y, yaw).scan, expected)


def test_processed_maps_are_cached_per_process() -> None:
    files = get_track(TRACK_A)
    first = SimulatorAdapter(VehicleParams(), 0.01)
    first.load_map(files)
    second = SimulatorAdapter(VehicleParams(), 0.01)
    second.load_map(files)

    assert files.map_yaml in _MAP_CACHE
    assert _MAP_CACHE[files.map_yaml]["dt"] is second._scanner.dt  # pyright: ignore[reportPrivateUsage]


def test_training_and_validation_envs_in_one_process_do_not_interfere() -> None:
    """The real pattern: a training env interrupted by validation episodes on another track."""
    actions = [np.array([0.1 * np.sin(k / 5), 0.3], dtype=np.float32) for k in range(60)]

    def run_train(interleave: bool) -> list[np.ndarray]:
        train_env = RacingEnv(EnvConfig(tracks=(TRACK_A,)))
        val_env = RacingEnv(EnvConfig(tracks=(TRACK_B,)))
        obs_trace = [train_env.reset(seed=4, options={"s": 30.0})[0]]
        for k, action in enumerate(actions):
            if interleave and k % 20 == 10:  # a "validation" burst mid-episode
                val_env.reset(seed=9, options={"s": 80.0})
                for _ in range(5):
                    val_env.step(np.array([0.0, 0.0], dtype=np.float32))
            obs, *_ = train_env.step(action)
            obs_trace.append(obs)
        return obs_trace

    for clean, interleaved in zip(run_train(False), run_train(True), strict=True):
        np.testing.assert_array_equal(clean, interleaved)
