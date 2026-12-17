"""Train TD3 or SAC on the training tracks; select checkpoints on the validation tracks.

Each run gets its own directory::

    runs/<algo>_seed<seed>_<utc-time>/
        config.yaml        everything needed to reproduce the run (incl. git revision at start)
        validation.jsonl   one row per periodic validation (summary + per-episode outcomes)
        best_model.zip     best checkpoint by validation (completion rate, then lap time)
        final_model.zip    weights at the end of training
        summary.yaml       best validation result and when it happened
        checkpoint/        latest model + replay buffer + monitor state, for resuming
        resumes.jsonl      one row per resume (if any)
        tb/                TensorBoard logs
"""

from __future__ import annotations

import json
import math
import shutil
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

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
_CHECKPOINT = "checkpoint"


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


class RunMonitor(BaseCallback):
    """Periodic validation (keeping the best model) and resumable checkpoints.

    Every ``eval_every`` steps: evaluate the deterministic policy on the validation tracks, log
    it, and save ``best_model.zip`` if it ranks best so far. Every ``checkpoint_every`` steps:
    save model, replay buffer and this callback's state to ``checkpoint/`` atomically. Also logs
    the training crash rate and episode progress.
    """

    def __init__(
        self,
        val_env: RacingEnv,
        val_tracks: Sequence[str],
        protocol: EvalProtocol,
        eval_every: int,
        checkpoint_every: int,
        run_dir: Path,
        name: str,
        restored: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self._val_env = val_env
        self._val_tracks = tuple(val_tracks)
        self._protocol = protocol
        self._eval_every = eval_every
        self._checkpoint_every = checkpoint_every
        self._run_dir = run_dir
        self._name = name
        self._crashes: deque[float] = deque(maxlen=_TRAIN_STATS_WINDOW)
        self._progress: deque[float] = deque(maxlen=_TRAIN_STATS_WINDOW)
        self._last_validated_step = -1
        self.best: Summary | None = None
        self.best_step: int | None = None
        if restored is not None:
            self._last_validated_step = int(restored["last_validated_step"])
            self.best_step = restored["best_step"]
            if restored["best"] is not None:
                b = restored["best"]
                lap = b["mean_lap_time_s"]
                self.best = Summary(
                    completion_rate=b["completion_rate"],
                    mean_lap_time_s=math.inf if lap is None else lap,
                    episodes=b["episodes"],
                )

    def _on_step(self) -> bool:
        dones: Sequence[bool] = self.locals["dones"]
        infos: Sequence[dict[str, Any]] = self.locals["infos"]
        for done, info in zip(dones, infos, strict=True):
            if done:
                self._crashes.append(float(info["crashed"]))
                self._progress.append(float(info["progress_m"]))
        if self.num_timesteps % self._eval_every == 0:
            self._validate()
        if self.num_timesteps % self._checkpoint_every == 0:
            self._checkpoint()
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

    def state(self) -> dict[str, Any]:
        best = self.best
        return {
            "num_timesteps": self.num_timesteps,
            "last_validated_step": self._last_validated_step,
            "best_step": self.best_step,
            "best": None if best is None else _summary_dict(best),
        }

    def _checkpoint(self) -> None:
        """Write model, replay buffer and state to ``checkpoint/``, replacing it atomically."""
        final = self._run_dir / _CHECKPOINT
        tmp = self._run_dir / f"{_CHECKPOINT}.tmp"
        old = self._run_dir / f"{_CHECKPOINT}.old"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        self.model.save(tmp / "model")
        replay_saver: Any = self.model  # TD3 and SAC both have save_replay_buffer
        replay_saver.save_replay_buffer(tmp / "replay_buffer")
        (tmp / "state.json").write_text(json.dumps(self.state()))
        shutil.rmtree(old, ignore_errors=True)
        if final.exists():
            final.rename(old)
        tmp.rename(final)
        shutil.rmtree(old, ignore_errors=True)


RunStatus = Literal["started", "resumed", "already_complete"]


@dataclass(frozen=True)
class RunOutcome:
    run_dir: Path
    status: RunStatus


def run_or_resume(
    cfg: AgentConfig,
    train_tracks: Sequence[str],
    val_tracks: Sequence[str],
    run_dir: Path,
    env_config: EnvConfig | None = None,
    extra_callbacks: Sequence[BaseCallback] = (),
) -> RunOutcome:
    """Train one agent in ``run_dir``; idempotent, so it is safe to call again after a crash.

    - ``final_model.zip`` exists: nothing to do.
    - A checkpoint exists: resume from it. This requires the same agent config and the same git
      revision as the original start; it continues the validation log and records the resume.
      A resumed run is not bit-identical to an uninterrupted one (RNG states are not restored).
    - Otherwise: start fresh. A leftover directory without a checkpoint is moved aside
      (``<name>.abandoned-<time>``), never deleted.
    """
    if (run_dir / "final_model.zip").is_file():
        return RunOutcome(run_dir, "already_complete")

    checkpoint = _find_checkpoint(run_dir)
    if checkpoint is None and run_dir.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_dir.rename(run_dir.with_name(f"{run_dir.name}.abandoned-{stamp}"))

    base = env_config or EnvConfig(tracks=tuple(train_tracks))
    train_cfg = base.model_copy(update={"tracks": tuple(train_tracks)})
    protocol = EvalProtocol(
        starts_per_track=cfg.eval_starts_per_track,
        time_limit_s=cfg.eval_time_limit_s,
        seed=VALIDATION_SEED,
    )
    val_cfg = eval_env_config(base, val_tracks, protocol)
    revision = git_revision()  # captured at the start: the code that actually runs
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    train_env = Monitor(RacingEnv(train_cfg))

    restored: dict[str, Any] | None = None
    model: TD3 | SAC
    if checkpoint is None:
        run_dir.mkdir(parents=True)
        record = {
            "agent": cfg.model_dump(mode="json"),
            "env": train_cfg.model_dump(mode="json"),
            "train_tracks": list(train_tracks),
            "validation": {"tracks": list(val_tracks), "protocol": protocol.model_dump()},
            "git_revision": revision,
            "versions": library_versions(),
            "created_utc": stamp,
        }
        _write_yaml(run_dir / "config.yaml", record)
        model = build_model(cfg, train_env, tensorboard_log=str(run_dir / "tb"))
        status: RunStatus = "started"
    else:
        record: Any = yaml.safe_load((run_dir / "config.yaml").read_text())
        stored = AgentConfig.model_validate(record["agent"])
        if stored != cfg:
            raise ValueError(f"{run_dir} holds a run with a different agent config; not resuming")
        if record["git_revision"] != revision or revision.endswith("-dirty"):
            raise RuntimeError(
                f"{run_dir} was started at {record['git_revision']}, the code is now at "
                f"{revision}; resume from a checkout of the original revision"
            )
        algo_cls = TD3 if cfg.algo == "td3" else SAC
        # SB3's `load(**kwargs)` is untyped; the declared type below restores the real one.
        model = algo_cls.load(checkpoint / "model", env=train_env, device=cfg.device)  # pyright: ignore[reportUnknownMemberType]
        model.tensorboard_log = str(run_dir / "tb")
        replay_loader: Any = model
        replay_loader.load_replay_buffer(checkpoint / "replay_buffer.pkl")
        restored = json.loads((checkpoint / "state.json").read_text())
        with (run_dir / "resumes.jsonl").open("a") as f:
            f.write(json.dumps({"utc": stamp, "from_step": _steps_done(model)}) + "\n")
        status = "resumed"

    monitor = RunMonitor(
        RacingEnv(val_cfg),
        val_tracks,
        protocol,
        eval_every=cfg.eval_every_steps,
        checkpoint_every=cfg.checkpoint_every_steps,
        run_dir=run_dir,
        name=cfg.algo,
        restored=restored,
    )
    remaining = cfg.total_steps - _steps_done(model)
    # SB3's `callback` annotation includes a bare Callable[..., Any], which strict mode flags.
    model.learn(  # pyright: ignore[reportUnknownMemberType]
        total_timesteps=remaining,
        callback=[monitor, *extra_callbacks],
        tb_log_name="run",
        reset_num_timesteps=checkpoint is None,
    )
    model.save(run_dir / "final_model")
    _write_yaml(
        run_dir / "summary.yaml",
        {
            "best_step": monitor.best_step,
            "best_validation": None if monitor.best is None else _summary_dict(monitor.best),
        },
    )
    return RunOutcome(run_dir, status)


def train(
    cfg: AgentConfig,
    train_tracks: Sequence[str],
    val_tracks: Sequence[str],
    runs_dir: Path,
    env_config: EnvConfig | None = None,
) -> Path:
    """Train (or resume) ``runs_dir/<algo>_seed<seed>`` and return that directory."""
    run_dir = runs_dir / f"{cfg.algo}_seed{cfg.seed}"
    return run_or_resume(cfg, train_tracks, val_tracks, run_dir, env_config).run_dir


def _steps_done(model: TD3 | SAC) -> int:
    # SB3 leaves `num_timesteps` unannotated.
    return int(model.num_timesteps)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]


def _find_checkpoint(run_dir: Path) -> Path | None:
    """The latest complete checkpoint (``checkpoint/``, or ``checkpoint.old/`` if a save was
    interrupted between renames)."""
    for name in (_CHECKPOINT, f"{_CHECKPOINT}.old"):
        candidate = run_dir / name
        if (candidate / "state.json").is_file():
            return candidate
    return None


def _summary_dict(summary: Summary) -> dict[str, Any]:
    lap = summary.mean_lap_time_s
    return {
        "completion_rate": summary.completion_rate,
        "mean_lap_time_s": lap if math.isfinite(lap) else None,
        "episodes": summary.episodes,
    }


def _write_yaml(path: Path, data: dict[str, Any]) -> None:
    # The types-pyyaml stub leaves one parameter (`width`) partially Unknown; the call is fine.
    path.write_text(yaml.safe_dump(data, sort_keys=False))  # pyright: ignore[reportUnknownMemberType]
