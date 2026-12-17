"""Construct classical baselines by name, and load / save their tuned parameters."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from f1tenth_rl.controllers import (
    Controller,
    FollowTheGap,
    FollowTheGapParams,
    PurePursuit,
    PurePursuitParams,
)
from f1tenth_rl.env.racing_env import RacingEnv

BaselineName = Literal["pure_pursuit", "follow_the_gap"]
BASELINE_NAMES: tuple[BaselineName, ...] = ("pure_pursuit", "follow_the_gap")

PARAM_MODELS: dict[BaselineName, type[BaseModel]] = {
    "pure_pursuit": PurePursuitParams,
    "follow_the_gap": FollowTheGapParams,
}

TUNED_DIR = Path(__file__).resolve().parents[2] / "configs" / "baselines"


def make_baseline(name: BaselineName, params: Mapping[str, Any], env: RacingEnv) -> Controller:
    """Build a baseline for ``env`` from a parameter mapping (validated by its Pydantic model)."""
    cfg = env.config
    if name == "pure_pursuit":
        return PurePursuit(
            PurePursuitParams.model_validate(params),
            env.action_scaler,
            wheelbase=cfg.vehicle.lf + cfg.vehicle.lr,
        )
    return FollowTheGap(
        FollowTheGapParams.model_validate(params), env.action_scaler, env.observation_spec
    )


def load_tuned_params(name: BaselineName, directory: Path = TUNED_DIR) -> dict[str, Any]:
    """Tuned parameters from ``configs/baselines/<name>.yaml``, validated."""
    path = directory / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"No tuned parameters at {path}; run `f1tenth-rl tune {name}`")
    data: Any = yaml.safe_load(path.read_text())  # Any: arbitrary YAML, validated just below
    if not isinstance(data, dict) or "params" not in data:
        raise ValueError(f"{path} has no 'params' section")
    return PARAM_MODELS[name].model_validate(data["params"]).model_dump()
