"""Hyperparameters for the SB3 agents.

Fairness rule (docs/decisions/0002): every hyperparameter the two algorithms share is set
explicitly to the same value for both, because SB3's own defaults differ (e.g. TD3's learning
rate defaults to 1e-3, SAC's to 3e-4). Only the genuinely algorithm-specific knobs differ.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Algo = Literal["td3", "sac"]


class AgentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    algo: Algo
    seed: int = 0
    total_steps: int = Field(default=500_000, ge=1)
    """Environment decisions (20 Hz), not physics steps."""
    device: str = "auto"

    # --- shared by TD3 and SAC (identical on purpose)
    learning_starts: int = Field(default=10_000, ge=0)
    """Uniform-random actions before learning starts, to seed the replay buffer."""
    buffer_size: int = Field(default=500_000, ge=1)
    batch_size: int = Field(default=256, ge=1)
    learning_rate: float = Field(default=3e-4, gt=0)
    gamma: float = Field(default=0.99, gt=0, lt=1)
    tau: float = Field(default=0.005, gt=0, le=1)
    net_arch: tuple[int, ...] = (256, 256)
    """Hidden layers of actor and critics."""
    train_freq: int = Field(default=1, ge=1)
    gradient_steps: int = Field(default=1, ge=1)

    # --- TD3 only
    exploration_noise: float = Field(default=0.1, ge=0)
    """Std of Gaussian action noise, in normalised action units."""
    policy_delay: int = Field(default=2, ge=1)
    target_policy_noise: float = Field(default=0.2, ge=0)
    target_noise_clip: float = Field(default=0.5, ge=0)

    # --- SAC uses automatic entropy tuning (SB3 defaults: ent_coef="auto", target = -dim(A)).

    # --- periodic validation for checkpoint selection
    eval_every_steps: int = Field(default=25_000, ge=1)
    eval_starts_per_track: int = Field(default=3, ge=1)
    """Starts per validation track. 3 x 2 tracks = 6 laps: with 4 laps (the pilot) one crash
    moved the completion rate by 25 points, making checkpoint selection noisy."""
    eval_time_limit_s: float = Field(default=200.0, gt=0)

    # --- resumability
    checkpoint_every_steps: int = Field(default=25_000, ge=1)
    """Save model + replay buffer (about 0.5 GB) so an interrupted run can resume."""
