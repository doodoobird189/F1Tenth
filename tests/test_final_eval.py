"""Tests for the final evaluation pipeline, on training tracks (test tracks are never used here)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from f1tenth_rl.agents import train as train_module
from f1tenth_rl.agents.config import AgentConfig
from f1tenth_rl.agents.train import run_or_resume
from f1tenth_rl.evaluation import EvalProtocol
from f1tenth_rl.final_eval import discover_jobs, run_final_evaluation

TRACK = "Catalunya"
TINY = {
    "total_steps": 150,
    "learning_starts": 50,
    "buffer_size": 1_000,
    "batch_size": 32,
    "net_arch": (32, 32),
    "eval_every_steps": 150,
    "eval_starts_per_track": 1,
    "eval_time_limit_s": 2.0,
    "checkpoint_every_steps": 150,
    "device": "cpu",
}
PROTOCOL = EvalProtocol(starts_per_track=1, time_limit_s=3.0)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory: pytest.TempPathFactory) -> Path:
    exp = tmp_path_factory.mktemp("exp")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train_module, "git_revision", lambda: "abc1234")
        for algo in ("td3", "sac"):
            cfg = AgentConfig.model_validate({"algo": algo, **TINY})
            run_or_resume(cfg, [TRACK], ["Monza"], exp / f"{algo}_seed0")
    return exp


def test_discovers_finished_runs_and_both_baselines(experiment: Path) -> None:
    jobs, env_config = discover_jobs(experiment)
    assert sorted((j.family, j.seed) for j in jobs if j.seed is not None) == [
        ("sac", 0),
        ("td3", 0),
    ]
    assert {j.family for j in jobs if j.seed is None} == {"pure_pursuit", "follow_the_gap"}
    assert env_config.action_repeat == 5


def test_final_evaluation_writes_episodes_meta_and_report(experiment: Path, tmp_path: Path) -> None:
    out = tmp_path / "final"
    run_final_evaluation(experiment, out, [TRACK], protocol=PROTOCOL, n_boot=100)

    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
    assert sorted(r["family"] for r in rows) == ["follow_the_gap", "pure_pursuit", "sac", "td3"]
    meta = yaml.safe_load((out / "meta.yaml").read_text())
    assert meta["tracks"] == [TRACK] and meta["protocol"]["starts_per_track"] == 1
    report = (out / "report.md").read_text()
    assert "TD3" in report and "Follow-the-Gap (tuned)" in report


def test_final_results_are_never_overwritten(experiment: Path, tmp_path: Path) -> None:
    out = tmp_path / "final"
    out.mkdir()
    with pytest.raises(FileExistsError, match="written once"):
        run_final_evaluation(experiment, out, [TRACK], protocol=PROTOCOL)


def test_unfinished_runs_block_the_final_evaluation(experiment: Path, tmp_path: Path) -> None:
    exp = tmp_path / "exp"
    shutil.copytree(experiment, exp)
    (exp / "sac_seed0" / "final_model.zip").unlink()
    with pytest.raises(RuntimeError, match="Unfinished runs"):
        discover_jobs(exp)


def test_runs_with_different_env_configs_are_not_comparable(
    experiment: Path, tmp_path: Path
) -> None:
    exp = tmp_path / "exp"
    shutil.copytree(experiment, exp)
    cfg_path = exp / "sac_seed0" / "config.yaml"
    record = yaml.safe_load(cfg_path.read_text())
    record["env"]["crash_penalty"] = 99.0
    cfg_path.write_text(yaml.safe_dump(record))
    with pytest.raises(RuntimeError, match="different env configs"):
        discover_jobs(exp)


def test_report_can_be_rebuilt_from_saved_episodes(experiment: Path, tmp_path: Path) -> None:
    from f1tenth_rl.final_eval import regenerate_report

    out = tmp_path / "final"
    run_final_evaluation(experiment, out, [TRACK], protocol=PROTOCOL, n_boot=100)
    original = (out / "report.md").read_text()
    episodes_before = (out / "episodes.jsonl").read_text()

    regenerate_report(out, n_boot=100)
    regenerate_report(out, n_boot=100)  # idempotent: the first report is preserved only once

    assert (out / "report-pooled-iqm.md").read_text() == original
    assert (out / "episodes.jsonl").read_text() == episodes_before  # no new simulation
    assert "Worst track" in (out / "report.md").read_text()
