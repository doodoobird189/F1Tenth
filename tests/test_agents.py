"""Tests for the SB3 agents: environment compatibility, fairness of settings, training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from f1tenth_rl.agents import train as train_module
from f1tenth_rl.agents.config import AgentConfig
from f1tenth_rl.agents.policy import SB3Controller
from f1tenth_rl.agents.train import build_model, run_or_resume, train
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


# ------------------------------------------------------------------ resumability


class Interrupt(Exception):
    """Simulates a crash or reboot mid-training (not KeyboardInterrupt, which pytest handles)."""


class InterruptAt(BaseCallback):
    def __init__(self, step: int) -> None:
        super().__init__()
        self._step = step

    def _on_step(self) -> bool:
        if self.num_timesteps == self._step:
            raise Interrupt
        return True


RESUMABLE = {**TINY, "total_steps": 300, "checkpoint_every_steps": 100}


@pytest.fixture
def fixed_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resuming requires a clean, unchanged revision; pin it so tests pass in a dirty tree."""
    monkeypatch.setattr(train_module, "git_revision", lambda: "abc1234")


@pytest.mark.usefixtures("fixed_revision")
def test_interrupted_run_resumes_from_checkpoint_and_completes(tmp_path: Path) -> None:
    cfg = AgentConfig.model_validate({"algo": "td3", **RESUMABLE})
    run_dir = tmp_path / "td3_seed0"

    with pytest.raises(Interrupt):
        run_or_resume(cfg, [TRAIN_TRACK], [VAL_TRACK], run_dir, extra_callbacks=[InterruptAt(250)])
    assert not (run_dir / "final_model.zip").exists()
    state = json.loads((run_dir / "checkpoint" / "state.json").read_text())
    assert state["num_timesteps"] == 200

    outcome = run_or_resume(cfg, [TRAIN_TRACK], [VAL_TRACK], run_dir)

    assert outcome.status == "resumed"
    assert (run_dir / "final_model.zip").is_file()
    rows = [json.loads(line) for line in (run_dir / "validation.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [100, 200, 300]
    resumes = [json.loads(line) for line in (run_dir / "resumes.jsonl").read_text().splitlines()]
    assert [r["from_step"] for r in resumes] == [200]
    assert TD3.load(run_dir / "final_model", device="cpu").num_timesteps == 300


@pytest.mark.usefixtures("fixed_revision")
def test_completed_run_is_not_retrained(tmp_path: Path) -> None:
    cfg = AgentConfig.model_validate({"algo": "sac", **RESUMABLE})
    run_dir = tmp_path / "sac_seed0"
    assert run_or_resume(cfg, [TRAIN_TRACK], [VAL_TRACK], run_dir).status == "started"
    mtime = (run_dir / "final_model.zip").stat().st_mtime

    assert run_or_resume(cfg, [TRAIN_TRACK], [VAL_TRACK], run_dir).status == "already_complete"
    assert (run_dir / "final_model.zip").stat().st_mtime == mtime


def test_resume_at_a_different_revision_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = AgentConfig.model_validate({"algo": "td3", **RESUMABLE})
    run_dir = tmp_path / "td3_seed0"
    monkeypatch.setattr(train_module, "git_revision", lambda: "abc1234")
    with pytest.raises(Interrupt):
        run_or_resume(cfg, [TRAIN_TRACK], [VAL_TRACK], run_dir, extra_callbacks=[InterruptAt(150)])

    monkeypatch.setattr(train_module, "git_revision", lambda: "def5678")
    with pytest.raises(RuntimeError, match="original revision"):
        run_or_resume(cfg, [TRAIN_TRACK], [VAL_TRACK], run_dir)


@pytest.mark.usefixtures("fixed_revision")
def test_resume_with_a_different_config_is_refused(tmp_path: Path) -> None:
    run_dir = tmp_path / "td3_seed0"
    cfg = AgentConfig.model_validate({"algo": "td3", **RESUMABLE})
    with pytest.raises(Interrupt):
        run_or_resume(cfg, [TRAIN_TRACK], [VAL_TRACK], run_dir, extra_callbacks=[InterruptAt(150)])

    changed = cfg.model_copy(update={"learning_rate": 1e-3})
    with pytest.raises(ValueError, match="different agent config"):
        run_or_resume(changed, [TRAIN_TRACK], [VAL_TRACK], run_dir)


@pytest.mark.usefixtures("fixed_revision")
def test_leftover_directory_without_checkpoint_is_moved_aside(tmp_path: Path) -> None:
    run_dir = tmp_path / "td3_seed0"
    run_dir.mkdir()
    (run_dir / "partial.txt").write_text("crashed before the first checkpoint")
    cfg = AgentConfig.model_validate({"algo": "td3", **RESUMABLE})

    assert run_or_resume(cfg, [TRAIN_TRACK], [VAL_TRACK], run_dir).status == "started"

    (abandoned,) = tmp_path.glob("td3_seed0.abandoned-*")
    assert (abandoned / "partial.txt").is_file()
    assert (run_dir / "final_model.zip").is_file()
