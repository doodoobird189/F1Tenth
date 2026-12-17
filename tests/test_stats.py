"""Tests for the aggregate statistics."""

from __future__ import annotations

import numpy as np
import pytest

from f1tenth_rl.evaluation.stats import (
    iqm,
    pooled_iqm,
    probability_of_improvement,
    stratified_bootstrap_ci,
)


def test_iqm_ignores_the_outer_quartiles() -> None:
    # Middle half of 1..8 is 3..6, mean 4.5; an extreme outlier in the top quartile is ignored.
    assert iqm(np.array([1, 2, 3, 4, 5, 6, 7, 1000.0])) == pytest.approx(4.5)


def test_iqm_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        iqm(np.array([]))


def test_pooled_iqm_combines_tracks() -> None:
    scores = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
    assert pooled_iqm(scores) == pytest.approx(2.5)


def test_bootstrap_interval_contains_point_and_shrinks_with_more_runs() -> None:
    rng = np.random.default_rng(0)
    few = {t: rng.normal(7.0, 0.3, size=5) for t in ("a", "b", "c")}
    many = {t: rng.normal(7.0, 0.3, size=200) for t in ("a", "b", "c")}

    ci_few = stratified_bootstrap_ci(few, n_boot=2000)
    ci_many = stratified_bootstrap_ci(many, n_boot=2000)

    assert ci_few.low <= ci_few.point <= ci_few.high
    assert (ci_many.high - ci_many.low) < (ci_few.high - ci_few.low)
    assert ci_many.low < 7.0 < ci_many.high


def test_bootstrap_is_reproducible_and_zero_width_for_constant_scores() -> None:
    scores = {"a": np.full(4, 6.5), "b": np.full(3, 7.5)}
    ci = stratified_bootstrap_ci(scores, n_boot=500, seed=3)
    assert ci == stratified_bootstrap_ci(scores, n_boot=500, seed=3)
    assert ci.low == ci.high == ci.point


def test_bootstrap_keeps_every_track_in_every_replicate() -> None:
    """Stratification: a statistic that needs all tracks never sees a missing one."""

    def needs_both(s: dict[str, np.ndarray]) -> float:  # type: ignore[type-arg]
        assert set(s) == {"a", "b"}
        return float(np.mean(s["a"]) - np.mean(s["b"]))

    scores = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([0.0])}
    ci = stratified_bootstrap_ci(scores, needs_both, n_boot=200)  # type: ignore[arg-type]
    assert ci.low <= ci.high


def test_probability_of_improvement() -> None:
    better = {"t": np.array([3.0, 4.0])}
    worse = {"t": np.array([1.0, 2.0])}
    tied = {"t": np.array([3.0, 4.0])}

    assert probability_of_improvement(better, worse) == 1.0
    assert probability_of_improvement(worse, better) == 0.0
    assert probability_of_improvement(better, tied) == pytest.approx(0.5)


def test_probability_of_improvement_averages_over_shared_tracks_only() -> None:
    a = {"t1": np.array([2.0]), "t2": np.array([0.0]), "only_a": np.array([9.0])}
    b = {"t1": np.array([1.0]), "t2": np.array([1.0])}
    assert probability_of_improvement(a, b) == pytest.approx(0.5)


def test_aggregate_does_not_trim_away_a_failing_track() -> None:
    """Regression: pooled IQM dropped the worst 25% of runs, which with 1 hard track out of 4
    was the whole hard track (the first final report showed 98% completion for agents that
    crash on most YasMarina laps)."""
    from f1tenth_rl.evaluation.stats import mean_of_track_means

    completion = {t: np.ones(5) for t in ("a", "b", "c")} | {"hard": np.zeros(5)}

    assert pooled_iqm(completion) == 1.0  # the old headline: the failing track vanishes
    assert mean_of_track_means(completion) == pytest.approx(0.75)
    ci = stratified_bootstrap_ci(completion, n_boot=200)
    assert ci.point == pytest.approx(0.75) and ci.high <= 0.75 + 1e-12
