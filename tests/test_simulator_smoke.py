"""Smoke test: the vendored simulator loads a real track and drives without errors.

Needs the real track files (``python -m f1tenth_rl.track_files``). It fails loudly instead of
skipping when they are missing, so CI can never pass without exercising the simulator.
"""

from __future__ import annotations

import numpy as np
import pytest
from f110_gym.envs.base_classes import Integrator, Simulator

from f1tenth_rl.track_files import TrackDataError, TrackFiles, get_track

# Upstream F110Env defaults (vehicle parameters for the 1/10-scale car).
VEHICLE_PARAMS = {
    "mu": 1.0489, "C_Sf": 4.718, "C_Sr": 5.4562, "lf": 0.15875, "lr": 0.17145, "h": 0.074,
    "m": 3.74, "I": 0.04712, "s_min": -0.4189, "s_max": 0.4189, "sv_min": -3.2, "sv_max": 3.2,
    "v_switch": 7.319, "a_max": 9.51, "v_min": -5.0, "v_max": 20.0, "width": 0.31, "length": 0.58,
}  # fmt: skip


@pytest.fixture(scope="module")
def catalunya() -> TrackFiles:
    try:
        return get_track("Catalunya")
    except TrackDataError as exc:
        pytest.fail(f"{exc}\nDownload the tracks with: python -m f1tenth_rl.track_files")


def test_drive_straight_from_centerline_start(catalunya: TrackFiles) -> None:
    centerline = np.loadtxt(catalunya.centerline, delimiter=",", comments="#")
    start, ahead = centerline[0, :2], centerline[5, :2]
    yaw = np.arctan2(*(ahead - start)[::-1])

    sim = Simulator(VEHICLE_PARAMS, num_agents=1, seed=0, time_step=0.01,
                    integrator=Integrator.RK4)  # fmt: skip
    sim.set_map(str(catalunya.map_yaml), ".png")
    sim.reset(np.array([[start[0], start[1], yaw]]))

    obs = None
    for _ in range(100):  # 1 s of simulated time at 2 m/s
        obs = sim.step(np.array([[0.0, 2.0]]))

    assert obs is not None
    scan = np.asarray(obs["scans"][0])
    assert scan.shape == (1080,)
    assert np.all(np.isfinite(scan))
    assert obs["collisions"][0] == 0
    travelled = np.hypot(obs["poses_x"][0] - start[0], obs["poses_y"][0] - start[1])
    assert 0.5 < travelled < 2.5, f"expected roughly 1-2 m of travel, got {travelled:.2f} m"
