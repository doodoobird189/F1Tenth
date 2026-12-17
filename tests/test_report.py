"""Tests for final-evaluation scoring and the markdown report (no simulation)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from f1tenth_rl.evaluation.report import markdown_report, run_scores, summarise_families


def ep(
    family: str, seed: int | None, track: str, outcome: str, lap: float | None
) -> dict[str, Any]:
    return {
        "family": family,
        "seed": seed,
        "track": track,
        "outcome": outcome,
        "lap_time_s": lap,
        "track_length_m": 400.0,
    }


ROWS = [
    # td3, two seeds, two tracks, two starts each
    ep("td3", 0, "A", "completed", 50.0), ep("td3", 0, "A", "completed", 50.0),
    ep("td3", 1, "A", "completed", 40.0), ep("td3", 1, "A", "crashed", None),
    ep("td3", 0, "B", "completed", 80.0), ep("td3", 0, "B", "completed", 80.0),
    ep("td3", 1, "B", "completed", 80.0), ep("td3", 1, "B", "completed", 80.0),
    # one deterministic baseline
    ep("follow_the_gap", None, "A", "completed", 100.0),
    ep("follow_the_gap", None, "A", "completed", 100.0),
    ep("follow_the_gap", None, "B", "timeout", None),
    ep("follow_the_gap", None, "B", "completed", 100.0),
]  # fmt: skip


def test_effective_speed_counts_failures_as_zero() -> None:
    scores = {(s.family, s.seed, s.track): s for s in run_scores(ROWS)}

    td3_1a = scores[("td3", 1, "A")]
    assert td3_1a.effective_speed == pytest.approx((400 / 40 + 0.0) / 2)  # 5.0
    assert td3_1a.completion_rate == 0.5
    assert td3_1a.mean_lap_time_s == pytest.approx(40.0)  # completed laps only
    ftg_b = scores[("follow_the_gap", None, "B")]
    assert ftg_b.effective_speed == pytest.approx(2.0)
    assert len(scores) == 6


def test_run_without_completions_has_nan_lap_time_and_zero_speed() -> None:
    (score,) = run_scores([ep("sac", 0, "A", "crashed", None)])
    assert score.effective_speed == 0.0 and math.isnan(score.mean_lap_time_s)


def test_family_summary_counts_runs_and_brackets_point_estimate() -> None:
    (td3,) = summarise_families(run_scores(ROWS), ["td3"], n_boot=500)
    assert td3.runs == 4
    assert td3.effective_speed.low <= td3.effective_speed.point <= td3.effective_speed.high


def test_markdown_report_contains_all_sections_and_labels() -> None:
    labels = {"td3": "TD3", "follow_the_gap": "Follow-the-Gap"}
    report = markdown_report(
        run_scores(ROWS), ["td3", "sac", "follow_the_gap"], labels, header="## Results", n_boot=200
    )

    assert report.startswith("## Results")
    assert "| TD3 | 4 |" in report
    assert "(B) |" in report  # worst-track column names follow-the-gap's weakest track
    assert "| Follow-the-Gap | 2 |" in report
    assert "SAC" not in report  # families without runs are omitted
    assert "Probability of improvement" in report
    assert "| A | " in report and "| B | " in report


def test_worst_track_is_not_named_when_all_tracks_tie() -> None:
    rows = [ep("pure_pursuit", None, t, "completed", 60.0) for t in ("A", "B", "C")]
    (summary,) = summarise_families(run_scores(rows), ["pure_pursuit"], n_boot=100)
    assert summary.worst_track == "all tracks"
    assert summary.worst_track_completion == 1.0
