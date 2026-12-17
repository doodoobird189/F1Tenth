"""Aggregate statistics for comparing controllers across seeds and tracks (docs/decisions/0003).

Follows Agarwal et al. (2021), "Deep RL at the Edge of the Statistical Precipice", implemented
directly in numpy:

- **Mean of per-track means** (headline aggregate): each track weighs equally, so a track where
  a controller fails cannot be trimmed away. Pooled IQM did exactly that (docs/decisions/0009).
- **IQM** (interquartile mean): the mean of the middle 50% of runs (scipy's ``trim_mean``
  convention, implemented here to avoid depending directly on scipy). Robust to a single freak seed
  (unlike the mean) while using more data than the median.
- **Stratified bootstrap CI:** resample runs (seeds) *within* each track, so every bootstrap
  replicate still covers every track, and recompute the statistic. Percentile intervals.
- **Probability of improvement:** P(score of a random run of A > score of a random run of B) on
  the same track, averaged over tracks (ties count half). This is the Mann-Whitney U statistic,
  normalised.

Scores are organised as ``{track: array of per-run scores}``; a "run" is one training seed of an
RL agent, evaluated over many start poses. Deterministic baselines have one run per track.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Scores = Mapping[str, FloatArray]
"""Per-track arrays of per-run scores."""


def iqm(values: FloatArray) -> float:
    """Interquartile mean: mean after trimming ``int(0.25 * n)`` values from each end."""
    x = np.sort(np.asarray(values, dtype=np.float64).ravel())
    if x.size == 0:
        raise ValueError("iqm of an empty array")
    cut = int(0.25 * x.size)
    return float(np.mean(x[cut : x.size - cut]))


def pooled_iqm(scores: Scores) -> float:
    """IQM over all runs on all tracks pooled together."""
    return iqm(np.concatenate([np.asarray(v, dtype=np.float64) for v in scores.values()]))


def mean_of_track_means(scores: Scores) -> float:
    """Mean over tracks of the mean over runs on each track: every track weighs the same.

    Use this, not :func:`pooled_iqm`, to aggregate across tracks of different difficulty. Pooled
    IQM trims the worst 25% of runs, and with one hard track out of four that is the entire hard
    track: the first final report showed 98% completion for agents that crash on most laps of
    YasMarina (docs/decisions/0009).
    """
    return float(np.mean([np.mean(np.asarray(v, dtype=np.float64)) for v in scores.values()]))


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float


def stratified_bootstrap_ci(
    scores: Scores,
    statistic: Callable[[Scores], float] = mean_of_track_means,
    *,
    n_boot: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Point estimate and percentile confidence interval of ``statistic``.

    Each bootstrap replicate resamples, with replacement, the runs *within* every track.
    """
    if not scores:
        raise ValueError("no scores")
    arrays = {k: np.asarray(v, dtype=np.float64).ravel() for k, v in scores.items()}
    if any(a.size == 0 for a in arrays.values()):
        raise ValueError("every track needs at least one run")
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_boot)
    for b in range(n_boot):
        resampled = {k: a[rng.integers(0, a.size, a.size)] for k, a in arrays.items()}
        replicates[b] = statistic(resampled)
    alpha = (1.0 - confidence) / 2.0
    bounds: FloatArray = np.quantile(replicates, [alpha, 1.0 - alpha])
    return Interval(point=statistic(arrays), low=float(bounds[0]), high=float(bounds[1]))


def probability_of_improvement(a: Scores, b: Scores) -> float:
    """Average over shared tracks of P(run of ``a`` scores higher than run of ``b``).

    Higher scores must mean better. Ties count as half.
    """
    tracks = sorted(set(a) & set(b))
    if not tracks:
        raise ValueError("no tracks in common")
    probs: list[float] = []
    for t in tracks:
        x = np.asarray(a[t], dtype=np.float64).ravel()[:, None]
        y = np.asarray(b[t], dtype=np.float64).ravel()[None, :]
        wins: FloatArray = (x > y).astype(np.float64) + 0.5 * (x == y).astype(np.float64)
        probs.append(float(wins.mean()))
    return float(np.mean(probs))
