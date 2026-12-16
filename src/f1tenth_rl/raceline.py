"""Race lines (optimised paths) and curvature-based speed profiles for Pure Pursuit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from f1tenth_rl.track import Centerline, distinct_vertex_mask

_RACELINE_COLUMNS = 7  # s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2


@dataclass(frozen=True)
class RaceLine:
    """A closed racing path and the target speed at each of its vertices."""

    path: Centerline
    """Geometry of the race line (track widths are not meaningful here)."""
    speeds: NDArray[np.float64]
    """Target speed in m/s at each vertex of ``path``, shape (n,)."""

    def speed_at(self, s: float) -> float:
        """Target speed at arc length ``s``, linearly interpolated between vertices."""
        i = self.path.segment_at(s)
        j = (i + 1) % self.path.num_segments
        t = (self.path.wrap_s(s) - self.path.s_vertices[i]) / self.path.segment_lengths[i]
        return float((1.0 - t) * self.speeds[i] + t * self.speeds[j])

    def blended_toward(self, centerline: Centerline, blend: float) -> RaceLine:
        """A safer line: each vertex's lateral offset from the centre line, scaled by ``blend``.

        ``blend=1`` keeps the race line, ``0`` gives the centre line. The published race lines
        run within about 0.1 m of the walls for this car (and through them on YasMarina), so a
        controller with any tracking error needs a margin. Speeds are copied unchanged, but they
        no longer match the blended geometry (blending re-introduces curvature the race line had
        smoothed out, e.g. in chicanes): use :func:`curvature_speed_profile` on the result.
        """
        if not 0.0 <= blend <= 1.0:
            raise ValueError("blend must be in [0, 1]")
        points = np.empty_like(self.path.points)
        for i, (x, y) in enumerate(self.path.points):
            proj = centerline.project(float(x), float(y))
            cx, cy, heading = centerline.pose_at(proj.s)
            offset = blend * proj.lateral_offset
            points[i] = (cx - np.sin(heading) * offset, cy + np.cos(heading) * offset)
        keep = distinct_vertex_mask(points)
        return RaceLine(path=Centerline.from_points(points[keep]), speeds=self.speeds[keep])

    @classmethod
    def from_csv(cls, path: Path) -> RaceLine:
        """Load a TUM-format race line (semicolon-separated, ``#`` comments)."""
        data = np.loadtxt(path, delimiter=";", comments="#", dtype=np.float64, ndmin=2)
        if data.shape[1] != _RACELINE_COLUMNS:
            raise ValueError(f"{path}: expected {_RACELINE_COLUMNS} columns, got {data.shape[1]}")
        points, speeds = data[:, 1:3], data[:, 5]
        if np.any(speeds <= 0) or not np.all(np.isfinite(speeds)):
            raise ValueError(f"{path}: race-line speeds must be positive and finite")
        keep = distinct_vertex_mask(points)  # files repeat the first point at the end
        return cls(path=Centerline.from_points(points[keep]), speeds=speeds[keep])


def path_curvature(path: Centerline, smoothing_m: float = 1.0) -> NDArray[np.float64]:
    """Unsigned curvature (1/m) at each vertex of a closed path.

    Uses the circle through each vertex and its neighbours (Menger curvature), then a circular
    moving average over about ``smoothing_m`` metres to suppress noise from vertex jitter.
    """
    prev_pts = np.roll(path.points, 1, axis=0)
    next_pts = np.roll(path.points, -1, axis=0)
    a = np.linalg.norm(path.points - prev_pts, axis=1)
    b = np.linalg.norm(next_pts - path.points, axis=1)
    c = np.linalg.norm(next_pts - prev_pts, axis=1)
    d1, d2 = path.points - prev_pts, next_pts - path.points
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    kappa = 2.0 * cross / np.maximum(a * b * c, 1e-12)

    k = max(1, round(smoothing_m / float(np.mean(path.segment_lengths))))
    if k > 1:
        kernel = np.ones(k) / k
        padded = np.concatenate([kappa[-k:], kappa, kappa[:k]])
        kappa = np.convolve(padded, kernel, mode="same")[k:-k]
    return kappa


def curvature_speed_profile(
    path: Centerline, *, max_lateral_accel: float, max_brake_decel: float, speed_max: float
) -> NDArray[np.float64]:
    """Highest safe target speed at each vertex of a closed path.

    1. Cornering limit: ``v = sqrt(max_lateral_accel / |curvature|)``, capped at ``speed_max``.
    2. Braking limit: a backward pass so the car can slow to each corner's speed in time,
       ``v[i] <= sqrt(v[i+1]**2 + 2 * max_brake_decel * ds)``. The loop is traversed twice so the
       limit propagates across the start line.
    """
    if min(max_lateral_accel, max_brake_decel, speed_max) <= 0:
        raise ValueError("acceleration limits and speed_max must be positive")
    kappa = path_curvature(path)
    v = np.minimum(speed_max, np.sqrt(max_lateral_accel / np.maximum(kappa, 1e-9)))
    n = path.num_segments
    ds = path.segment_lengths  # ds[i]: distance from vertex i to vertex i + 1
    for step in range(2 * n):
        i = (n - 1 - step) % n
        j = (i + 1) % n
        v[i] = min(v[i], float(np.sqrt(v[j] ** 2 + 2.0 * max_brake_decel * ds[i])))
    return v
