"""Tests for the SB3 agents: environment compatibility, fairness of settings, training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from f1tenth_rl.agents.config import AgentConfig
from f1tenth_rl.agents.policy import SB3Controller
from f1tenth_rl.agents.train import build_model, train
from f1tenth_rl.env import EnvConfig, RacingEnv
from f1tenth_rl.evaluation import EvalProtocol, eval_env_config, evaluate

TRAIN_TRACK = "Catalunya"
VAL_TRACK = "Monza"  # stands in for validation in tests; real validation tracks stay untouched

TINY = {
    "total_steps": 200,
    "learning_starts": 50,
    "buffer_size": 1_000,
    "batch_size": 32,
    "net_arch": (32, 32),
    "eval_every_steps": 100,
    "eval_starts_per_track": 1,
    "eval_time_limit_s": 3.0,
    "device": "cpu",
}


def test_env_passes_sb3_checker() -> None:
    check_env(RacingEnv(EnvConfig(tracks=(TRAIN_TRACK,))), warn=True)


def test_shared_hyperparameters_are_identical_across_algorithms() -> None:
    env = Monitor(RacingEnv(EnvConfig(tracks=(TRAIN_TRACK,))))
    td3 = build_model(AgentConfig(algo="td3", device="cpu"), env, tensorboard_log=None)
    sac = build_model(AgentConfig(algo="sac", device="cpu"), env, tensorboard_log=None)
    assert isinstance(td3, TD3) and isinstance(sac, SAC)

    for attr in ("learning_rate", "buffer_size", "batch_size", "gamma", "tau", "learning_starts"):
        assert getattr(td3, attr) == getattr(sac, attr), attr
    assert td3.policy_kwargs["net_arch"] == sac.policy_kwargs["net_arch"] == [256, 256]


@pytest.mark.parametrize("algo", ["td3", "sac"])
def test_tiny_training_run_writes_reproducible_artifacts(algo: str, tmp_path: Path) -> None:
    cfg = AgentConfig.model_validate({"algo": algo, **TINY})

    run_dir = train(cfg, [TRAIN_TRACK], [VAL_TRACK], runs_dir=tmp_path)

    for name in ("config.yaml", "summary.yaml", "best_model.zip", "final_model.zip"):
        assert (run_dir / name).is_file(), name
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["agent"]["algo"] == algo
    assert config["train_tracks"] == [TRAIN_TRACK]
    assert config["git_revision"]
    rows = [json.loads(line) for line in (run_dir / "validation.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [100, 200]
    assert rows[0]["new_best"] is True


def test_trained_policy_runs_in_the_evaluation_runner(tmp_path: Path) -> None:
    run_dir = train(
        AgentConfig.model_validate({"algo": "sac", **TINY}), [TRAIN_TRACK], [VAL_TRACK], tmp_path
    )
    model = SAC.load(run_dir / "best_model", device="cpu")
    protocol = EvalProtocol(starts_per_track=1, time_limit_s=2.0)
    env = RacingEnv(eval_env_config(EnvConfig(tracks=(TRAIN_TRACK,)), [TRAIN_TRACK], protocol))
    controller = SB3Controller(model, "sac")

    (result,) = evaluate(controller, env, [TRAIN_TRACK], protocol)

    assert result.controller == "sac"
    action = controller.act(env.reset(seed=0)[0], {})
    assert action.shape == (2,) and np.all(np.abs(action) <= 1.0)
