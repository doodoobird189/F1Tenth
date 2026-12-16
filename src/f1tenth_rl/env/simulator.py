"""Typed adapter around the vendored, untyped F1TENTH ``Simulator``.

This is the only module that touches ``f110_gym`` directly. Everything else works with the typed
:class:`SimState` and :class:`SimulatorAdapter` below, so strict type checking holds across the
rest of the package and the simulator could be swapped without touching the environment.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from f110_gym.envs.base_classes import Integrator, Simulator  # pyright: ignore[reportMissingTypeStubs]
from numpy.typing import NDArray

from f1tenth_rl.env.config import VehicleParams
from f1tenth_rl.env.observation import LIDAR_BEAMS, LIDAR_FOV_RAD
from f1tenth_rl.track_files import TrackFiles


@dataclass(frozen=True)
class SimState:
    """Ego-vehicle state after one simulator step."""

    scan: NDArray[np.float64]
    """LiDAR ranges in metres, shape (1080,), ordered right to left."""
    x: float
    y: float
    yaw: float
    speed: float
    """Longitudinal speed in m/s (the simulator does not report lateral velocity)."""
    yaw_rate: float
    """Rad/s."""
    collided: bool


class SimulatorAdapter:
    """One car in the F1TENTH simulator, with typed inputs and outputs."""

    def __init__(self, vehicle: VehicleParams, sim_dt: float, seed: int = 0) -> None:
        with warnings.catch_warnings():
            # Upstream warns that RK4 differs from older gym versions; RK4 is our deliberate choice.
            warnings.filterwarnings("ignore", message="Chosen integrator is RK4")
            self._sim: Any = Simulator(  # Any: untyped vendored class, wrapped here only.
                vehicle.model_dump(),
                num_agents=1,
                seed=seed,
                time_step=sim_dt,
                integrator=Integrator.RK4,
            )
        scanner = self._sim.agents[0].scan_simulator
        if (int(scanner.num_beams), float(scanner.fov)) != (LIDAR_BEAMS, LIDAR_FOV_RAD):
            raise RuntimeError(
                f"Simulator LiDAR ({scanner.num_beams} beams, {scanner.fov} rad) does not match "
                f"the observation's assumption ({LIDAR_BEAMS} beams, {LIDAR_FOV_RAD} rad)"
            )
        self._map: Path | None = None

    @property
    def loaded_map(self) -> Path | None:
        return self._map

    def load_map(self, track: TrackFiles) -> None:
        """Load the track's occupancy map (about 0.2 s). No-op if it is already loaded."""
        if self._map == track.map_yaml:
            return
        self._sim.set_map(str(track.map_yaml), track.map_image.suffix)
        self._map = track.map_yaml

    def reseed_scan_noise(self, seed: int) -> None:
        """Reseed the LiDAR noise generator, so a seeded episode is fully reproducible."""
        # The vendored RaceCar creates its scan RNG once, at construction; replace it.
        self._sim.agents[0].scan_rng = np.random.default_rng(seed)

    def reset(self, x: float, y: float, yaw: float) -> SimState:
        """Place the car at rest at the given pose and return its first observation."""
        if self._map is None:
            raise RuntimeError("load_map must be called before reset")
        self._sim.reset(np.array([[x, y, yaw]], dtype=np.float64))
        # The simulator only produces a scan when stepped; step once with zero commands.
        return self.step(0.0, 0.0)

    def step(self, steer: float, speed: float) -> SimState:
        """Advance one physics step with a target steering angle (rad) and speed (m/s)."""
        raw: dict[str, Any] = self._sim.step(np.array([[steer, speed]], dtype=np.float64))
        return SimState(
            scan=np.asarray(raw["scans"][0], dtype=np.float64),
            x=float(raw["poses_x"][0]),
            y=float(raw["poses_y"][0]),
            yaw=float(raw["poses_theta"][0]),
            speed=float(raw["linear_vels_x"][0]),
            yaw_rate=float(raw["ang_vels_z"][0]),
            collided=bool(raw["collisions"][0]),
        )
