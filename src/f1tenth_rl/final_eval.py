"""Final evaluation: every controller on the held-out test tracks, once.

This is the only code path that reads the test split (the CLI passes
``TRACK_SPLIT.tracks("test", allow_test=True)``). It evaluates the tuned baselines and the best
checkpoint (selected on validation) of every finished RL run, all from the same start poses with
the same noise seeds, and writes::

    results/final/<experiment>/
        episodes.jsonl   one row per episode (EpisodeResult fields + family + seed)
        meta.yaml        protocol, tracks, controllers, env config, git revision, versions
        report.md        aggregate statistics (see evaluation/report.py)

It refuses to overwrite existing results: re-running until the numbers look good would turn
the test set into a validation set.
"""

from __future__ import annotations

import json
import multiprocessing
import re
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from f1tenth_rl.agents.policy import SB3Controller
from f1tenth_rl.baselines import BASELINE_NAMES, load_tuned_params, make_baseline
from f1tenth_rl.controllers.base import Controller
from f1tenth_rl.env.config import EnvConfig
from f1tenth_rl.env.racing_env import RacingEnv
from f1tenth_rl.evaluation.report import markdown_report, run_scores
from f1tenth_rl.evaluation.runner import EvalProtocol, eval_env_config, evaluate
from f1tenth_rl.provenance import git_revision, library_versions

FINAL_PROTOCOL = EvalProtocol(starts_per_track=10, seed=1)
FAMILIES = ("td3", "sac", "follow_the_gap", "pure_pursuit")
LABELS = {
    "td3": "TD3",
    "sac": "SAC",
    "follow_the_gap": "Follow-the-Gap (tuned)",
    "pure_pursuit": "Pure Pursuit (tuned, map-based)",
}
_RUN_NAME = re.compile(r"^(td3|sac)_seed(\d+)$")


@dataclass(frozen=True)
class Job:
    family: str
    seed: int | None
    model_path: str | None = None
    """RL: path to ``best_model.zip``."""
    params: dict[str, Any] | None = None
    """Baselines: tuned parameters."""


def discover_jobs(
    experiment_dir: Path, tuned_dir: Path | None = None
) -> tuple[list[Job], EnvConfig]:
    """Jobs for every finished RL run in ``experiment_dir`` plus both tuned baselines.

    Returns the env config shared by all runs. Raises if any run is unfinished or if runs were
    trained with different env configs.
    """
    jobs: list[Job] = []
    env_configs: dict[str, EnvConfig] = {}
    unfinished: list[str] = []
    for run_dir in sorted(p for p in experiment_dir.iterdir() if p.is_dir()):
        match = _RUN_NAME.match(run_dir.name)
        if match is None:
            continue
        if not (run_dir / "final_model.zip").is_file():
            unfinished.append(run_dir.name)
            continue
        record: Any = yaml.safe_load((run_dir / "config.yaml").read_text())
        env_configs[run_dir.name] = EnvConfig.model_validate(record["env"])
        jobs.append(
            Job(family=match[1], seed=int(match[2]), model_path=str(run_dir / "best_model.zip"))
        )
    if unfinished:
        raise RuntimeError(f"Unfinished runs in {experiment_dir}: {unfinished}")
    if not jobs:
        raise RuntimeError(f"No finished RL runs in {experiment_dir}")
    distinct = {c.model_dump_json(exclude={"tracks"}) for c in env_configs.values()}
    if len(distinct) != 1:
        raise RuntimeError("Runs were trained with different env configs; not comparable")
    for name in BASELINE_NAMES:
        params = (
            load_tuned_params(name) if tuned_dir is None else load_tuned_params(name, tuned_dir)
        )
        jobs.append(Job(family=name, seed=None, params=params))
    return jobs, next(iter(env_configs.values()))


# --------------------------------------------------------------- parallel workers

_worker_env: RacingEnv | None = None
_worker_tracks: tuple[str, ...] = ()
_worker_protocol: EvalProtocol | None = None


def _init_worker(env_config: EnvConfig, protocol: EvalProtocol) -> None:
    global _worker_env, _worker_tracks, _worker_protocol  # per-process state
    import torch

    torch.set_num_threads(1)  # one process per core; avoid oversubscription
    _worker_env = RacingEnv(env_config)
    _worker_tracks = env_config.tracks
    _worker_protocol = protocol


def _run_job(job: Job) -> list[dict[str, Any]]:
    assert _worker_env is not None and _worker_protocol is not None, "worker not initialised"
    controller: Controller
    if job.model_path is not None:
        from stable_baselines3 import SAC, TD3

        algo_cls = TD3 if job.family == "td3" else SAC
        model = algo_cls.load(job.model_path, device="cpu")  # pyright: ignore[reportUnknownMemberType]
        controller = SB3Controller(model, job.family)
    else:
        assert job.params is not None
        controller = make_baseline(job.family, job.params, _worker_env)  # type: ignore[arg-type]
    results = evaluate(controller, _worker_env, _worker_tracks, _worker_protocol)
    return [{**asdict(r), "family": job.family, "seed": job.seed} for r in results]


def run_final_evaluation(
    experiment_dir: Path,
    out_dir: Path,
    tracks: Sequence[str],
    protocol: EvalProtocol = FINAL_PROTOCOL,
    workers: int = 1,
    tuned_dir: Path | None = None,
    n_boot: int = 5000,
) -> Path:
    """Evaluate all controllers on ``tracks`` and write results to ``out_dir`` (must not exist)."""
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; final results are written once")
    jobs, train_env_config = discover_jobs(experiment_dir, tuned_dir)
    env_config = eval_env_config(train_env_config, tracks, protocol)
    revision = git_revision()

    if workers <= 1:
        _init_worker(env_config, protocol)
        per_job = [_run_job(job) for job in jobs]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(env_config, protocol),
        ) as pool:
            per_job = list(pool.map(_run_job, jobs))
    rows = [row for job_rows in per_job for row in job_rows]

    out_dir.mkdir(parents=True)
    with (out_dir / "episodes.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    meta = {
        "experiment": str(experiment_dir),
        "tracks": list(tracks),
        "protocol": protocol.model_dump(),
        "controllers": [{"family": j.family, "seed": j.seed} for j in jobs],
        "env": env_config.model_dump(mode="json"),
        "git_revision": revision,
        "versions": library_versions(),
    }
    # The types-pyyaml stub leaves one parameter (`width`) partially Unknown; the call is fine.
    (out_dir / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))  # pyright: ignore[reportUnknownMemberType]
    (out_dir / "report.md").write_text(
        _report(rows, meta, analysis_revision=revision, n_boot=n_boot)
    )
    return out_dir


def regenerate_report(out_dir: Path, n_boot: int = 5000) -> Path:
    """Rebuild ``report.md`` from the saved episodes, without running any simulation.

    The first report is kept once as ``report-pooled-iqm.md``: it used pooled IQM, which trimmed
    away a failing track, and the change of statistic was made after seeing it
    (docs/decisions/0009), so both stay visible.
    """
    episodes = out_dir / "episodes.jsonl"
    if not episodes.is_file():
        raise FileNotFoundError(f"No saved episodes at {episodes}")
    rows = [json.loads(line) for line in episodes.read_text().splitlines()]
    meta: Any = yaml.safe_load((out_dir / "meta.yaml").read_text())
    first = out_dir / "report-pooled-iqm.md"
    if not first.exists():
        (out_dir / "report.md").rename(first)
    report = _report(rows, meta, analysis_revision=git_revision(), n_boot=n_boot)
    (out_dir / "report.md").write_text(report)
    return out_dir / "report.md"


def _report(
    rows: Sequence[dict[str, Any]], meta: dict[str, Any], analysis_revision: str, n_boot: int
) -> str:
    tracks = meta["tracks"]
    starts = meta["protocol"]["starts_per_track"]
    header = (
        f"## Final evaluation on held-out tracks: {', '.join(tracks)}\n\n"
        f"{starts} start poses per track, identical for every controller. "
        f"Effective lap speed = track length / lap time, with a crash or timeout counted as 0. "
        f"Evaluated at revision `{meta['git_revision']}`; report generated at "
        f"`{analysis_revision}`."
    )
    return markdown_report(run_scores(rows), FAMILIES, LABELS, header=header, n_boot=n_boot)
