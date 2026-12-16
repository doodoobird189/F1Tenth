"""Validated configuration for :class:`~f1tenth_rl.env.racing_env.RacingEnv`.

Configs will be loaded from YAML, so they are validated at this boundary with Pydantic:
frozen (no mutation after construction) and ``extra="forbid"`` (a misspelt key is an error, not a
silently ignored setting, which is how v1's config drifted away from what the code did).
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

_SIM_LIDAR_BEAMS = 1080  # mirrors simulator.LIDAR_BEAMS; kept here to avoid an import cycle


class VehicleParams(BaseModel):
    """Single-track vehicle model parameters. Defaults are upstream F1TENTH gym's 1/10-scale car.

    Names follow the simulator's parameter dictionary (``C_Sf``, ``I`` ...), hence the
    non-snake-case fields.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mu: float = 1.0489
    C_Sf: float = 4.718
    C_Sr: float = 5.4562
    lf: float = 0.15875
    lr: float = 0.17145
    h: float = 0.074
    m: float = 3.74
    I: float = 0.04712  # noqa: E741
    s_min: float = -0.4189
    s_max: float = 0.4189
    sv_min: float = -3.2
    sv_max: float = 3.2
    v_switch: float = 7.319
    a_max: float = 9.51
    v_min: float = -5.0
    v_max: float = 20.0
    width: float = 0.31
    length: float = 0.58


class EnvConfig(BaseModel):
    """Everything that defines the RL task. See docs/decisions/0004 for the rationale."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tracks: tuple[str, ...] = Field(min_length=1)
    """Track pool; one is sampled per episode unless reset options name one."""

    # --- timing
    sim_dt: float = Field(default=0.01, gt=0)
    """Physics step, seconds."""
    action_repeat: int = Field(default=5, ge=1)
    """Physics steps per decision: 5 x 0.01 s gives 20 Hz control."""

    # --- actions
    speed_min: float = Field(default=1.0, gt=0)
    """Slowest target speed, m/s. Above zero so the car cannot park."""
    speed_max: float = Field(default=8.0, gt=0)
    """Fastest target speed, m/s. The same cap applies to every controller."""

    # --- observation
    lidar_blocks: int = Field(default=108, ge=1)
    """LiDAR values in the observation; 1080 beams are min-pooled in blocks of 1080 / this."""
    lidar_max_range: float = Field(default=10.0, gt=0)
    """Ranges are clipped to this many metres, then scaled to [0, 1]."""
    yaw_rate_scale: float = Field(default=4.0, gt=0)
    """Yaw rate (rad/s) that maps to 1.0 in the observation; larger values are clipped."""

    # --- episode
    max_episode_steps: int = Field(default=1000, ge=1)
    """Decisions before the episode is truncated (1000 x 0.05 s = 50 s)."""
    max_laps: int | None = Field(default=None, ge=1)
    """If set, truncate once this many laps are completed (used for evaluation)."""
    spawn_lateral_noise_m: float = Field(default=0.3, ge=0)
    """Random spawns are offset sideways by up to this much (uniform)."""
    spawn_yaw_noise_rad: float = Field(default=0.1, ge=0)
    """Random spawns are rotated by up to this much (uniform)."""
    progress_window_m: float = Field(default=2.0, gt=0)
    """Arc-length search window for the progress tracker."""

    # --- reward
    crash_penalty: float = Field(default=10.0, ge=0)
    steer_rate_weight: float = Field(default=0.1, ge=0)
    """Weight on the squared change in normalised steering action between decisions."""

    vehicle: VehicleParams = Field(default_factory=VehicleParams)

    @property
    def decision_dt(self) -> float:
        """Seconds per decision."""
        return self.sim_dt * self.action_repeat

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.speed_min >= self.speed_max:
            raise ValueError("speed_min must be below speed_max")
        if self.speed_max > self.vehicle.v_max:
            raise ValueError("speed_max exceeds the vehicle's v_max")
        if _SIM_LIDAR_BEAMS % self.lidar_blocks != 0:
            raise ValueError(f"lidar_blocks must divide {_SIM_LIDAR_BEAMS}")
        if len(set(self.tracks)) != len(self.tracks):
            raise ValueError("tracks contains duplicates")
        return self
