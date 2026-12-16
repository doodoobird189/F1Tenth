"""Train TD3 or SAC on the training tracks; select checkpoints on the validation tracks.

Each run gets its own directory::

    runs/<algo>_seed<seed>_<utc-time>/
        config.yaml        everything needed to reproduce the run (incl. git revision at start)
        validation.jsonl   one row per periodic validation (summary + per-episode outcomes)
        best_model.zip     best checkpoint by validation (completion rate, then lap time)
        final_model.zip    weights at the end of training
        summary.yaml       best validation result and when it happened
        tb/                TensorBoard logs
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise

from f1tenth_rl.agents.config import AgentConfig
from f1tenth_rl.agents.policy import SB3Controller
from f1tenth_rl.env.config import EnvConfig
from f1tenth_rl.env.racing_env import RacingEnv
from f1tenth_rl.evaluation.runner import EvalProtocol, Summary, eval_env_config, evaluate, summarise
from f1tenth_rl.provenance import git_revision, library_versions

VALIDATION_SEED = 0
"""Validation start poses are the same for every run (common random numbers across seeds)."""

_TRAIN_STATS_WINDOW = 100


def build_model(cfg: AgentConfig, env: Monitor, tensorboard_log: str | None) -> TD3 | SAC:
    """Construct the SB3 agent with the shared hyperparameters set explicitly for both."""
    common: dict[str, Any] = {
        "learning_rate": cfg.learning_rate,
        "buffer_size": cfg.buffer_size,
        "learning_starts": cfg.learning_starts,
        "batch_size": cfg.batch_size,
        "tau": cfg.tau,
        "gamma": cfg.gamma,
        "train_freq": cfg.train_freq,
        "gradient_steps": cfg.gradient_steps,
        "policy_kwargs": {"net_arch": list(cfg.net_arch)},
        "tensorboard_log": tensorboard_log,
        "seed": cfg.seed,
        "device": cfg.device,
        "verbose": 0,
    }
    if cfg.algo == "td3":
        n_actions = int(np.prod(env.action_space.shape or (2,)))
        noise = NormalActionNoise(
            mean=np.zeros(n_actions), sigma=np.full(n_actions, cfg.exploration_noise)
        )
        return TD3(
            "MlpPolicy",
            env,
            action_noise=noise,
            policy_delay=cfg.policy_delay,
            target_policy_noise=cfg.target_policy_noise,
            target_noise_clip=cfg.target_noise_clip,
            **common,
        )
    return SAC("MlpPolicy", env, **common)


class ValidationCallback(BaseCallback):
    """Every ``every`` steps: evaluate the deterministic policy on the validation tracks, log it,
    and keep the best checkpoint. Also logs training crash rate and episode progress."""

    def __init__(
        self,
        val_env: RacingEnv,
        val_tracks: Sequence[str],
        protocol: EvalProtocol,
        every: int,
        run_dir: Path,
        name: str,
    ) -> None:
        super().__init__(verbose=0)
        self._val_env = val_env
        self._val_tracks = tuple(val_tracks)
        self._protocol = protocol
        self._every = every
        self._run_dir = run_dir
        self._name = name
        self._crashes: deque[float] = deque(maxlen=_TRAIN_STATS_WINDOW)
        self._progress: deque[float] = deque(maxlen=_TRAIN_STATS_WINDOW)
        self._last_validated_step = -1
        self.best: Summary | None = None
        self.best_step: int | None = None

    def _on_step(self) -> bool:
        dones: Sequence[bool] = self.locals["dones"]
        infos: Sequence[dict[str, Any]] = self.locals["infos"]
        for done, info in zip(dones, infos, strict=True):
            if done:
                self._crashes.append(float(info["crashed"]))
                self._progress.append(float(info["progress_m"]))
        if self.num_timesteps % self._every == 0:
            self._validate()
        return True

    def _on_training_end(self) -> None:
        if self._last_validated_step != self.num_timesteps:
            self._validate()

    def _validate(self) -> None:
        self._last_validated_step = self.num_timesteps
        results = evaluate(
            SB3Controller(self.model, self._name), self._val_env, self._val_tracks, self._protocol
        )
        summary = summarise(results)
        lap = summary.mean_lap_time_s
        self.logger.record("validation/completion_rate", summary.completion_rate)
        self.logger.record(
            "validation/mean_lap_time_s", lap if math.isfinite(lap) else float("nan")
        )
        if self._crashes:
            self.logger.record("train/crash_rate", float(np.mean(self._crashes)))
            self.logger.record("train/episode_progress_m", float(np.mean(self._progress)))
        self.logger.dump(self.num_timesteps)

        improved = self.best is None or summary.rank_key() < self.best.rank_key()
        if improved:
            self.best, self.best_step = summary, self.num_timesteps
            self.model.save(self._run_dir / "best_model")
        row = {
            "step": self.num_timesteps,
            "completion_rate": summary.completion_rate,
            "mean_lap_time_s": lap if math.isfinite(lap) else None,
            "new_best": improved,
            "episodes": [asdict(r) for r in results],
        }
        with (self._run_dir / "validation.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")


def train(
    cfg: AgentConfig,
    train_tracks: Sequence[str],
    val_tracks: Sequence[str],
    runs_dir: Path,
    env_config: EnvConfig | None = None,
) -> Path:
    """Train one agent and return its run directory."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = runs_dir / f"{cfg.algo}_seed{cfg.seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    base = env_config or EnvConfig(tracks=tuple(train_tracks))
    train_cfg = base.model_copy(update={"tracks": tuple(train_tracks)})
    protocol = EvalProtocol(
        starts_per_track=cfg.eval_starts_per_track,
        time_limit_s=cfg.eval_time_limit_s,
        seed=VALIDATION_SEED,
    )
    val_cfg = eval_env_config(base, val_tracks, protocol)

    record = {
        "agent": cfg.model_dump(mode="json"),
        "env": train_cfg.model_dump(mode="json"),
        "train_tracks": list(train_tracks),
        "validation": {"tracks": list(val_tracks), "protocol": protocol.model_dump()},
        "git_revision": git_revision(),  # captured at the start: the code that actually ran
        "versions": library_versions(),
        "created_utc": stamp,
    }
    _write_yaml(run_dir / "config.yaml", record)

    train_env = Monitor(RacingEnv(train_cfg))
    model = build_model(cfg, train_env, tensorboard_log=str(run_dir / "tb"))
    callback = ValidationCallback(
        RacingEnv(val_cfg), val_tracks, protocol, cfg.eval_every_steps, run_dir, name=cfg.algo
    )
    # SB3's `callback` annotation includes a bare Callable[..., Any], which strict mode flags.
    model.learn(total_timesteps=cfg.total_steps, callback=callback, tb_log_name="run")  # pyright: ignore[reportUnknownMemberType]
    model.save(run_dir / "final_model")

    best = callback.best
    _write_yaml(
        run_dir / "summary.yaml",
        {
            "best_step": callback.best_step,
            "best_validation": None
            if best is None
            else {
                "completion_rate": best.completion_rate,
                "mean_lap_time_s": best.mean_lap_time_s
                if math.isfinite(best.mean_lap_time_s)
                else None,
                "episodes": best.episodes,
            },
        },
    )
    return run_dir


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    # The types-pyyaml stub leaves one parameter (`width`) partially Unknown; the call is fine.
    path.write_text(yaml.safe_dump(data, sort_keys=False))  # pyright: ignore[reportUnknownMemberType]
