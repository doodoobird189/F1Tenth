"""Turn final-evaluation episodes into per-run scores and a markdown report.

A **run** is one controller instance on one track: an RL agent trained with one seed, or a
(deterministic) tuned baseline, evaluated from every protocol start pose on that track.

Per-run scores:

- **effective lap speed** (primary): mean over start poses of ``track length / lap time``,
  counting an episode that did not complete as 0. It folds reliability and pace into one number
  and is comparable across tracks of different lengths.
- **completion rate:** fraction of start poses with a completed lap.
- **lap time:** mean over completed laps only (NaN if none).

Aggregates use :mod:`f1tenth_rl.evaluation.stats`: the mean over tracks of per-track means (every
track weighs equally) with stratified bootstrap CIs over runs, the worst track's completion rate,
and probability of improvement between controllers. Pooled IQM is not used for the headline: it
trimmed away a whole failing track (docs/decisions/0009).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from f1tenth_rl.evaluation.stats import (
    Interval,
    probability_of_improvement,
    stratified_bootstrap_ci,
)


@dataclass(frozen=True)
class RunScore:
    family: str
    """Controller family: ``td3``, ``sac``, ``pure_pursuit`` or ``follow_the_gap``."""
    seed: int | None
    """Training seed for RL runs; ``None`` for baselines."""
    track: str
    effective_speed: float
    completion_rate: float
    mean_lap_time_s: float
    starts: int


def run_scores(rows: Sequence[Mapping[str, Any]]) -> list[RunScore]:
    """Group episode rows (``EpisodeResult`` fields plus ``family`` and ``seed``) into runs."""
    groups: dict[tuple[str, int | None, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["family"], row["seed"], row["track"])].append(row)
    scores: list[RunScore] = []
    for (family, seed, track), episodes in sorted(groups.items(), key=lambda kv: str(kv[0])):
        speeds = [
            e["track_length_m"] / e["lap_time_s"] if e["outcome"] == "completed" else 0.0
            for e in episodes
        ]
        laps = [e["lap_time_s"] for e in episodes if e["outcome"] == "completed"]
        scores.append(
            RunScore(
                family=family,
                seed=seed,
                track=track,
                effective_speed=float(np.mean(speeds)),
                completion_rate=sum(e["outcome"] == "completed" for e in episodes) / len(episodes),
                mean_lap_time_s=float(np.mean(laps)) if laps else math.nan,
                starts=len(episodes),
            )
        )
    return scores


def by_track(scores: Sequence[RunScore], family: str, metric: str) -> dict[str, np.ndarray]:
    """``{track: array of per-run values}`` of one metric for one family."""
    out: dict[str, list[float]] = defaultdict(list)
    for s in scores:
        if s.family == family:
            out[s.track].append(float(getattr(s, metric)))
    return {t: np.asarray(v, dtype=np.float64) for t, v in out.items()}


@dataclass(frozen=True)
class FamilySummary:
    family: str
    runs: int
    effective_speed: Interval
    completion_rate: Interval
    worst_track: str
    worst_track_completion: float


def summarise_families(
    scores: Sequence[RunScore], families: Sequence[str], *, n_boot: int = 5000, seed: int = 0
) -> list[FamilySummary]:
    out: list[FamilySummary] = []
    for family in families:
        speed = by_track(scores, family, "effective_speed")
        if not speed:
            continue
        completion = by_track(scores, family, "completion_rate")
        per_track = {t: float(np.mean(v)) for t, v in completion.items()}
        worst = min(per_track, key=lambda t: per_track[t])
        tied = len(set(per_track.values())) == 1  # naming one track would imply a weak spot
        out.append(
            FamilySummary(
                family=family,
                runs=sum(len(v) for v in speed.values()),
                effective_speed=stratified_bootstrap_ci(speed, n_boot=n_boot, seed=seed),
                completion_rate=stratified_bootstrap_ci(completion, n_boot=n_boot, seed=seed),
                worst_track="all tracks" if tied else worst,
                worst_track_completion=per_track[worst],
            )
        )
    return out


def markdown_report(
    scores: Sequence[RunScore],
    families: Sequence[str],
    labels: Mapping[str, str],
    *,
    header: str,
    n_boot: int = 5000,
) -> str:
    """A self-contained markdown report: aggregate table, pairwise PoI, per-track table."""
    summaries = summarise_families(scores, families, n_boot=n_boot)
    lines = [header, ""]
    lines += [
        "### Aggregate over test tracks",
        "",
        "Mean over tracks (each track weighted equally) of the per-track mean over runs; 95%",
        "stratified bootstrap confidence intervals over runs. *Worst track* is the track with the",
        "lowest completion rate.",
        "",
        "| Controller | Runs | Effective lap speed (m/s) | Completion rate | Worst track |",
        "|---|---:|---|---|---|",
    ]
    for s in summaries:
        e, c = s.effective_speed, s.completion_rate
        lines.append(
            f"| {labels.get(s.family, s.family)} | {s.runs} "
            f"| {e.point:.2f} [{e.low:.2f}, {e.high:.2f}] "
            f"| {c.point:.0%} [{c.low:.0%}, {c.high:.0%}] "
            f"| {s.worst_track_completion:.0%} ({s.worst_track}) |"
        )

    present = [s.family for s in summaries]
    if len(present) > 1:
        lines += [
            "",
            "### Probability of improvement (effective lap speed, row beats column)",
            "",
            "| | " + " | ".join(labels.get(f, f) for f in present) + " |",
            "|---|" + "---:|" * len(present),
        ]
        for a in present:
            cells: list[str] = []
            for b in present:
                if a == b:
                    cells.append("-")
                else:
                    p = probability_of_improvement(
                        by_track(scores, a, "effective_speed"),
                        by_track(scores, b, "effective_speed"),
                    )
                    cells.append(f"{p:.2f}")
            lines.append(f"| {labels.get(a, a)} | " + " | ".join(cells) + " |")

    tracks = sorted({s.track for s in scores})
    lines += [
        "",
        "### Per track: mean lap time over completed laps (s), and completion rate",
        "",
        "| Track | " + " | ".join(labels.get(f, f) for f in present) + " |",
        "|---|" + "---|" * len(present),
    ]
    for track in tracks:
        cells: list[str] = []
        for family in present:
            runs = [s for s in scores if s.family == family and s.track == track]
            laps = [s.mean_lap_time_s for s in runs if not math.isnan(s.mean_lap_time_s)]
            completion = float(np.mean([s.completion_rate for s in runs]))
            lap = f"{np.mean(laps):.2f}" if laps else "-"
            cells.append(f"{lap} ({completion:.0%})")
        lines.append(f"| {track} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
