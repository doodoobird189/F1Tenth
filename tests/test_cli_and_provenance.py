"""Tests for provenance capture and the shared episode summary."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pytest

from f1tenth_rl import cli
from f1tenth_rl.evaluation import EpisodeResult, summarise
from f1tenth_rl.provenance import git_revision, library_versions
from f1tenth_rl.tuning import Trial


def _result(outcome: str, lap: float | None) -> EpisodeResult:
    return EpisodeResult(
        controller="x", track="t", start_index=0, spawn_s=0.0, outcome=outcome,  # type: ignore[arg-type]
        lap_time_s=lap, progress_m=0.0, track_length_m=1.0, elapsed_s=0.0, mean_speed=0.0,
        rms_lateral_m=0.0, mean_abs_steer_change=0.0, decisions=1,
    )  # fmt: skip


def test_summarise_counts_completion_and_averages_completed_laps_only() -> None:
    s = summarise(
        [_result("completed", 60.0), _result("completed", 62.0), _result("crashed", None)]
    )
    assert s.completion_rate == pytest.approx(2 / 3)
    assert s.mean_lap_time_s == pytest.approx(61.0)
    assert s.episodes == 3


def test_summarise_without_completions_has_infinite_lap_time() -> None:
    assert summarise([_result("timeout", None)]).mean_lap_time_s == math.inf


def test_summarise_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="zero episodes"):
        summarise([])


def test_provenance_reports_revision_and_versions() -> None:
    assert git_revision()  # a short sha (maybe "-dirty") inside the repo, "unknown" outside
    versions = library_versions()
    assert {"python", "numpy", "torch", "stable-baselines3"} <= set(versions)


def test_tune_command_captures_revision_before_tuning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: the revision used to be read after tuning, when the run's own output files
    had already made the working tree dirty."""
    calls: list[str] = []

    def fake_revision() -> str:
        calls.append("revision")
        return "abc1234"

    def fake_tune(*args: object, **kwargs: object) -> list[Trial]:
        calls.append("tune")
        return [Trial(index=0, params={}, results=(_result("completed", 50.0),))]

    monkeypatch.setattr(cli, "git_revision", fake_revision)
    monkeypatch.setattr(cli, "tune", fake_tune)
    monkeypatch.setattr(cli, "TUNED_DIR", tmp_path / "configs")
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path / "results")

    cli.cmd_tune(argparse.Namespace(baseline="pure_pursuit", budget=1, starts=1, seed=0, workers=1))

    assert calls == ["revision", "tune"]
    assert "git_revision: abc1234" in (tmp_path / "configs" / "pure_pursuit.yaml").read_text()


def test_untracked_files_do_not_mark_the_revision_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a run's own (untracked) output files made the next run look dirty."""
    import subprocess

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-q",
        "--allow-empty", "-m", "init")  # fmt: skip
    monkeypatch.chdir(tmp_path)

    (tmp_path / "output.yaml").write_text("result: 1\n")
    assert not git_revision().endswith("-dirty")

    (tmp_path / "tracked.txt").write_text("a\n")
    git("add", "tracked.txt")
    assert git_revision().endswith("-dirty")
