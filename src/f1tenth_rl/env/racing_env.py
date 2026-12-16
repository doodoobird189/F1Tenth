"""Gymnasium environment for single-car F1TENTH racing.

``RacingEnv`` adapts the raw simulator to the standard RL interface. It owns spawning, action
scaling, the observation, the reward, and episode endings, so every controller (RL or classical)
is trained and evaluated under exactly the same rules. Design notes: docs/decisions/0004.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from f1tenth_rl.env.actions import ActionScaler
from f1tenth_rl.env.config import EnvConfig
from f1tenth_rl.env.observation import ObservationSpec, build_observation
from f1tenth_rl.env.reward import compute_reward, episode_end
from f1tenth_rl.env.simulator import SimState, SimulatorAdapter
from f1tenth_rl.track import Centerline, ProgressStep, ProgressTracker
from f1tenth_rl.track_files import TrackFiles, get_track

Obs = NDArray[np.float32]
Action = NDArray[np.float32]

RESET_OPTION_KEYS = frozenset({"track", "s", "lateral_offset", "yaw_offset"})
_INITIAL_ACTION = np.array([0.0, -1.0], dtype=np.float32)  # straight, slowest: the car is at rest


class RacingEnv(gym.Env[Obs, Action]):
    """One car racing alone on a track from a configurable pool.

    **Reset options** (all optional), e.g. for reproducible evaluation starts::

        env.reset(seed=0, options={"track": "Spielberg", "s": 120.0})

    - ``track``: track name from the pool; otherwise sampled uniformly.
    - ``s``: spawn arc length in metres; otherwise uniform over the lap. When ``s`` is given,
      the spawn is exact (no noise) unless offsets are also given.
    - ``lateral_offset``: metres left (+) or right (-) of the centre line.
    - ``yaw_offset``: radians relative to the track direction.

    **Episode endings:** ``terminated`` only on a crash; ``truncated`` at ``max_episode_steps``
    or once ``max_laps`` laps are completed.

    **Reset info:** ``track``, ``spawn_s``, ``lateral_offset``, ``x``, ``y``, ``yaw``, ``speed``.

    **Info keys** on every step: ``track``, ``reward_terms``, ``progress_m``, ``laps``,
    ``lap_time_s`` (sim time from spawn to the first completed lap, else ``None``),
    ``elapsed_s``, ``crashed``, ``x``, ``y``, ``yaw``, ``speed``, ``lateral_offset``,
    ``steer_cmd``, ``speed_cmd``.
    """

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012 (Gymnasium's API shape)

    def __init__(self, config: EnvConfig, tracks_root: Path | None = None) -> None:
        super().__init__()
        self.config = config
        self._tracks: dict[str, tuple[TrackFiles, Centerline]] = {}
        for name in config.tracks:
            files = get_track(name, tracks_root)
            self._tracks[name] = (files, Centerline.from_csv(files.centerline))

        self._sim = SimulatorAdapter(config.vehicle, config.sim_dt)
        self._scaler = ActionScaler(
            steer_max=config.vehicle.s_max,
            speed_min=config.speed_min,
            speed_max=config.speed_max,
        )
        self._obs_spec = ObservationSpec(
            lidar_blocks=config.lidar_blocks,
            lidar_max_range=config.lidar_max_range,
            speed_max=config.speed_max,
            yaw_rate_scale=config.yaw_rate_scale,
        )
        low, high = self._obs_spec.bounds()
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Per-episode state, set by reset().
        self._track_name: str | None = None
        self._tracker: ProgressTracker | None = None
        self._prev_action = _INITIAL_ACTION.copy()
        self._prev_prev_action = _INITIAL_ACTION.copy()
        self._steps = 0
        self._sim_steps = 0
        self._lap_time_s: float | None = None

    # ------------------------------------------------------------------ public API

    @property
    def action_scaler(self) -> ActionScaler:
        """Converts between normalised actions and physical controls (for classical controllers)."""
        return self._scaler

    @property
    def observation_spec(self) -> ObservationSpec:
        """Layout and scaling of observations (sensor-only controllers decode LiDAR with it)."""
        return self._obs_spec

    def track_length(self, track: str) -> float:
        """Centre-line length of a track in this env's pool, metres."""
        if track not in self._tracks:
            raise ValueError(f"Track {track!r} is not in this env's pool {list(self._tracks)}")
        return self._tracks[track][1].length

    @property
    def centerline(self) -> Centerline:
        """Centre line of the current episode's track."""
        return self._require_tracker().centerline

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Obs, dict[str, Any]]:
        super().reset(seed=seed)
        opts = dict(options or {})
        unknown = set(opts) - RESET_OPTION_KEYS
        if unknown:
            raise ValueError(
                f"Unknown reset options {sorted(unknown)}; allowed: {sorted(RESET_OPTION_KEYS)}"
            )

        name = opts.get("track")
        if name is None:
            name = self.config.tracks[int(self.np_random.integers(len(self.config.tracks)))]
        if name not in self._tracks:
            raise ValueError(f"Track {name!r} is not in this env's pool {list(self._tracks)}")
        files, centerline = self._tracks[name]

        x, y, yaw, s0 = self._spawn_pose(centerline, opts)
        self._sim.load_map(files)
        self._sim.reseed_scan_noise(int(self.np_random.integers(2**31)))
        state = self._sim.reset(x, y, yaw)
        if state.collided:
            raise RuntimeError(f"Spawn at s={s0:.2f} on {name} is already in collision")

        self._track_name = name
        self._tracker = ProgressTracker(centerline, window_m=self.config.progress_window_m)
        projection = self._tracker.reset(state.x, state.y, s_hint=s0)
        self._prev_action = _INITIAL_ACTION.copy()
        self._prev_prev_action = _INITIAL_ACTION.copy()
        self._steps = 0
        self._sim_steps = 1  # reset() steps the simulator once to obtain a scan
        self._lap_time_s = None

        info = {
            "track": name,
            "spawn_s": s0,
            "lateral_offset": projection.lateral_offset,
            "x": state.x,
            "y": state.y,
            "yaw": state.yaw,
            "speed": state.speed,
        }
        return self._observe(state), info

    def step(self, action: Action) -> tuple[Obs, float, bool, bool, dict[str, Any]]:
        tracker = self._require_tracker()
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        steer, speed = self._scaler.to_controls(a)  # validates shape and finiteness

        delta_s = 0.0
        state: SimState | None = None
        progress: ProgressStep | None = None
        for _ in range(self.config.action_repeat):
            state = self._sim.step(steer, speed)
            self._sim_steps += 1
            progress = tracker.update(state.x, state.y)
            delta_s += progress.delta_s
            laps = progress.laps_completed
            if laps >= 1 and self._lap_time_s is None:
                self._lap_time_s = self._sim_steps * self.config.sim_dt
            if state.collided or (
                self.config.max_laps is not None and laps >= self.config.max_laps
            ):
                break  # stop mid-repeat: crashes and lap times are resolved per physics step
        # action_repeat >= 1 is enforced by EnvConfig, so the loop ran at least once.
        assert state is not None and progress is not None
        self._steps += 1

        terms = compute_reward(
            delta_s,
            steer_change=float(a[0] - self._prev_action[0]),
            crashed=state.collided,
            max_progress_per_decision=self.config.speed_max * self.config.decision_dt,
            steer_rate_weight=self.config.steer_rate_weight,
            crash_penalty=self.config.crash_penalty,
        )
        terminated, truncated = episode_end(
            crashed=state.collided,
            steps=self._steps,
            laps=progress.laps_completed,
            max_steps=self.config.max_episode_steps,
            max_laps=self.config.max_laps,
        )

        self._prev_prev_action = self._prev_action
        self._prev_action = a.copy()
        info: dict[str, Any] = {
            "track": self._track_name,
            "reward_terms": asdict(terms),
            "progress_m": progress.progress,
            "laps": progress.laps_completed,
            "lap_time_s": self._lap_time_s,
            "elapsed_s": self._sim_steps * self.config.sim_dt,
            "crashed": state.collided,
            "x": state.x,
            "y": state.y,
            "yaw": state.yaw,
            "speed": state.speed,
            "lateral_offset": progress.projection.lateral_offset,
            "steer_cmd": steer,
            "speed_cmd": speed,
        }
        return self._observe(state), terms.total, terminated, truncated, info

    # ------------------------------------------------------------------ helpers

    def _require_tracker(self) -> ProgressTracker:
        if self._tracker is None:
            raise RuntimeError("Call reset() before step()")
        return self._tracker

    def _observe(self, state: SimState) -> Obs:
        return build_observation(
            state.scan,
            speed=state.speed,
            yaw_rate=state.yaw_rate,
            prev_action=self._prev_action,
            prev_prev_action=self._prev_prev_action,
            spec=self._obs_spec,
        )

    def _spawn_pose(
        self, centerline: Centerline, opts: dict[str, Any]
    ) -> tuple[float, float, float, float]:
        """Return ``(x, y, yaw, s)`` for the spawn, from options or sampled."""
        cfg = self.config
        if "s" in opts:
            s0 = centerline.wrap_s(float(opts["s"]))
            lateral = float(opts.get("lateral_offset", 0.0))
            yaw_offset = float(opts.get("yaw_offset", 0.0))
        else:
            s0 = float(self.np_random.uniform(0.0, centerline.length))
            noise_lat = cfg.spawn_lateral_noise_m
            noise_yaw = cfg.spawn_yaw_noise_rad
            lateral = float(
                opts.get("lateral_offset", self.np_random.uniform(-noise_lat, noise_lat))
            )
            yaw_offset = float(
                opts.get("yaw_offset", self.np_random.uniform(-noise_yaw, noise_yaw))
            )

        x, y, track_yaw = centerline.pose_at(s0)
        seg = centerline.segment_at(s0)
        half_width = float(min(centerline.width_left[seg], centerline.width_right[seg]))
        clearance = half_width - cfg.vehicle.width / 2
        if abs(lateral) > clearance:
            raise ValueError(
                f"lateral_offset {lateral:.2f} m leaves the track (limit {clearance:.2f} m)"
            )
        # Unit normal to the left of the driving direction.
        x += -math.sin(track_yaw) * lateral
        y += math.cos(track_yaw) * lateral
        return x, y, track_yaw + yaw_offset, s0
