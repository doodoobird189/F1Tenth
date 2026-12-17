"""Track geometry and lap progress along a closed centre line.

Two pieces with separate responsibilities:

- :class:`Centerline` is immutable geometry. It projects a position onto the closed polyline,
  giving the arc-length coordinate ``s``, the signed lateral offset, and the track heading.
- :class:`ProgressTracker` is per-episode state. It turns successive positions into signed
  progress and completed laps.

**Progress is net signed arc length since the spawn point.** Driving backwards subtracts, so
progress cannot be farmed by reversing, weaving, or rocking across the start line. A lap is
complete each time net progress reaches one track length, wherever the car spawned.

**After a reset, projections are searched only within a window of arc length** around the
previous position. On tracks where two sections run close together, a global nearest-point
search can jump to the wrong section. The local window cannot, because the other section is far
away *along the track*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

_MIN_POINTS = 3
_DUPLICATE_TOL_M = 1e-9


def distinct_vertex_mask(points: FloatArray) -> NDArray[np.bool_]:
    """True for vertices to keep on a closed loop: drops any vertex that duplicates its successor,
    including a closing vertex that repeats the first one.

    Use it to filter per-vertex data (e.g. race-line speeds) consistently with the geometry.
    """
    pts = np.asarray(points, dtype=np.float64)
    nxt = np.roll(pts, -1, axis=0)
    return np.linalg.norm(nxt - pts, axis=1) > _DUPLICATE_TOL_M


@dataclass(frozen=True)
class Projection:
    """Where a position lies relative to the centre line."""

    s: float
    """Arc length of the closest centre-line point, in [0, length)."""
    lateral_offset: float
    """Signed distance from the centre line in metres; positive is left of the driving direction."""
    distance: float
    """Unsigned distance to the closest centre-line point (equals ``abs(lateral_offset)`` except
    near polyline corners, where the closest point is a vertex)."""
    segment: int
    """Index ``i`` of the closest segment, from vertex ``i`` to vertex ``i + 1`` (wrapping)."""
    heading: float
    """Track direction at the closest point, in radians."""


@dataclass(frozen=True)
class Centerline:
    """A closed centre line, ordered in the driving direction.

    Build with :meth:`from_points` or :meth:`from_csv`; they validate the input and precompute
    the per-segment arrays. Segment ``i`` runs from ``points[i]`` to ``points[(i + 1) % n]``.
    """

    points: FloatArray
    """Vertices, shape (n, 2)."""
    width_right: FloatArray
    """Distance from the centre line to the right boundary at each vertex, shape (n,)."""
    width_left: FloatArray
    """Distance from the centre line to the left boundary at each vertex, shape (n,)."""
    s_vertices: FloatArray = field(repr=False)
    """Arc length at each vertex, shape (n,), starting at 0."""
    segment_vectors: FloatArray = field(repr=False)
    """``points[i + 1] - points[i]``, shape (n, 2)."""
    segment_lengths: FloatArray = field(repr=False)
    """Shape (n,)."""
    length: float
    """Total length of the closed loop, in metres."""

    @classmethod
    def from_points(
        cls,
        points: FloatArray,
        width_right: FloatArray | None = None,
        width_left: FloatArray | None = None,
    ) -> Centerline:
        """Validate vertices and precompute segment geometry.

        A closing vertex that repeats the first one is dropped (the loop closes implicitly), and
        so are consecutive duplicates.

        Raises:
            ValueError: on wrong shapes, non-finite values, negative widths, or fewer than
                three distinct vertices.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError(f"points must have shape (n, 2), got {pts.shape}")
        n_in = pts.shape[0]
        w_r = np.ones(n_in) if width_right is None else np.asarray(width_right, dtype=np.float64)
        w_l = np.ones(n_in) if width_left is None else np.asarray(width_left, dtype=np.float64)
        if w_r.shape != (n_in,) or w_l.shape != (n_in,):
            raise ValueError("width arrays must have shape (n,) matching points")
        if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(w_r)) and np.all(np.isfinite(w_l))):
            raise ValueError("centre line contains non-finite values")
        if np.any(w_r < 0) or np.any(w_l < 0):
            raise ValueError("track widths must be non-negative")

        keep = distinct_vertex_mask(pts)
        pts, w_r, w_l = pts[keep], w_r[keep], w_l[keep]
        if pts.shape[0] < _MIN_POINTS:
            raise ValueError(f"need at least {_MIN_POINTS} distinct vertices, got {pts.shape[0]}")

        vectors = np.roll(pts, -1, axis=0) - pts
        lengths = np.linalg.norm(vectors, axis=1)
        s_vertices = np.concatenate(([0.0], np.cumsum(lengths)[:-1]))
        return cls(
            points=pts,
            width_right=w_r,
            width_left=w_l,
            s_vertices=s_vertices,
            segment_vectors=vectors,
            segment_lengths=lengths,
            length=float(lengths.sum()),
        )

    @classmethod
    def from_csv(cls, path: Path) -> Centerline:
        """Load a TUM-format centre line CSV: ``x_m, y_m, w_tr_right_m, w_tr_left_m``."""
        data = np.loadtxt(path, delimiter=",", comments="#", dtype=np.float64, ndmin=2)
        if data.shape[1] != 4:
            raise ValueError(f"{path}: expected 4 columns, got {data.shape[1]}")
        return cls.from_points(data[:, :2], width_right=data[:, 2], width_left=data[:, 3])

    @property
    def num_segments(self) -> int:
        return int(self.points.shape[0])

    def wrap_s(self, s: float) -> float:
        """Map any arc length onto [0, length)."""
        return float(s % self.length)

    def signed_ds(self, s_from: float, s_to: float) -> float:
        """Shortest signed arc-length step from ``s_from`` to ``s_to``, in [-length/2, length/2).

        Positive means forward in the driving direction, including across the start line.
        """
        half = self.length / 2.0
        return float((s_to - s_from + half) % self.length - half)

    def segment_at(self, s: float) -> int:
        """Index of the segment containing arc length ``s`` (wrapped onto the loop)."""
        return int(np.searchsorted(self.s_vertices, self.wrap_s(s), side="right")) - 1

    def pose_at(self, s: float) -> tuple[float, float, float]:
        """Position and heading ``(x, y, yaw)`` of the centre line at arc length ``s``."""
        s = self.wrap_s(s)
        i = self.segment_at(s)
        t = (s - self.s_vertices[i]) / self.segment_lengths[i]
        x, y = self.points[i] + t * self.segment_vectors[i]
        dx, dy = self.segment_vectors[i]
        return float(x), float(y), math.atan2(dy, dx)

    def project(self, x: float, y: float, segments: NDArray[np.intp] | None = None) -> Projection:
        """Project a position onto the centre line.

        Args:
            x, y: Position in map coordinates.
            segments: Candidate segment indices to search. ``None`` searches the whole track;
                pass a window (see :meth:`window`) to avoid jumping between nearby sections.
        """
        idx = np.arange(self.num_segments) if segments is None else segments
        a = self.points[idx]
        d = self.segment_vectors[idx]
        seg_len = self.segment_lengths[idx]
        rel = np.array([x, y]) - a

        t = np.clip(np.einsum("ij,ij->i", rel, d) / seg_len**2, 0.0, 1.0)
        closest = a + t[:, None] * d
        dist = np.hypot(x - closest[:, 0], y - closest[:, 1])
        k = int(np.argmin(dist))

        i = int(idx[k])
        dx, dy = float(d[k, 0]), float(d[k, 1])
        # 2-D cross product of the unit tangent with the offset: positive means left.
        lateral = (dx * float(rel[k, 1]) - dy * float(rel[k, 0])) / float(seg_len[k])
        s = self.wrap_s(float(self.s_vertices[i] + t[k] * seg_len[k]))
        return Projection(
            s=s,
            lateral_offset=lateral,
            distance=float(dist[k]),
            segment=i,
            heading=math.atan2(dy, dx),
        )

    def window(self, segment: int, half_width_m: float) -> NDArray[np.intp]:
        """Indices of segments that lie within ``half_width_m`` of arc length of ``segment``,
        either side, wrapping around the loop.

        Selection is by actual arc length, not a fixed segment count, so the window stays local
        even where segment lengths vary (e.g. densely sampled hairpins next to long straights).
        """
        half_loop = self.length / 2.0
        s_start = float(self.s_vertices[segment])
        s_end = s_start + float(self.segment_lengths[segment])
        # Signed arc length from this segment's start to every segment's start, in [-L/2, L/2).
        offset = (self.s_vertices - s_start + half_loop) % self.length - half_loop
        seg_end_offset = offset + self.segment_lengths
        overlaps = (seg_end_offset >= -half_width_m) & (offset <= (s_end - s_start) + half_width_m)
        return np.flatnonzero(overlaps).astype(np.intp)


@dataclass(frozen=True)
class ProgressStep:
    """Result of one :meth:`ProgressTracker.update`."""

    delta_s: float
    """Signed arc length moved since the previous update (negative when going backwards)."""
    progress: float
    """Net signed arc length since the last reset, in metres."""
    laps_completed: int
    """Number of times net progress has reached a full track length (never negative)."""
    projection: Projection


class ProgressTracker:
    """Tracks net progress and completed laps for one car over one episode.

    Call :meth:`reset` with the spawn position, then :meth:`update` with each new position.
    Updates must be close together (less than ``window_m`` of travel apart); at 8 m/s and
    20 Hz the car moves 0.4 m per update, well inside the default 2 m window. Keep the window
    small: near a hairpin the other side of the track can be close in arc length too.
    """

    def __init__(self, centerline: Centerline, window_m: float = 2.0) -> None:
        if window_m <= 0:
            raise ValueError("window_m must be positive")
        if window_m >= centerline.length / 4:
            raise ValueError("window_m must be well below the track length")
        self._centerline = centerline
        self._window_m = window_m
        self._last: Projection | None = None
        self._last_xy: tuple[float, float] | None = None
        self._progress = 0.0

    @property
    def centerline(self) -> Centerline:
        return self._centerline

    def reset(self, x: float, y: float, s_hint: float | None = None) -> Projection:
        """Start a new episode at ``(x, y)``.

        Args:
            s_hint: Approximate arc length of the spawn point. Pass it whenever it is known
                (spawn poses come from :meth:`Centerline.pose_at`): it restricts the search to
                a window around ``s_hint``. Without it the search is global, which can snap to
                the wrong section where two parts of the track run close together.
        """
        cl = self._centerline
        candidates = None if s_hint is None else cl.window(cl.segment_at(s_hint), self._window_m)
        self._last = cl.project(x, y, candidates)
        self._last_xy = (x, y)
        self._progress = 0.0
        return self._last

    def update(self, x: float, y: float) -> ProgressStep:
        """Advance to the new position and return the progress made.

        Raises:
            RuntimeError: if called before :meth:`reset`, or if the car moved further than
                ``window_m`` since the previous update. That is a teleport (a missing reset or a
                broken caller): the local search window would no longer contain the car.

        Being far from the centre line is *not* an error: the occupancy maps have drivable
        space beyond the nominal track width, so a car can be 2 m off-centre without crashing.
        """
        if self._last is None or self._last_xy is None:
            raise RuntimeError("ProgressTracker.update called before reset")
        moved = math.hypot(x - self._last_xy[0], y - self._last_xy[1])
        if moved > self._window_m:
            raise RuntimeError(
                f"Moved {moved:.2f} m in one update (window {self._window_m} m); "
                "call reset() after teleporting the car."
            )
        candidates = self._centerline.window(self._last.segment, self._window_m)
        proj = self._centerline.project(x, y, candidates)
        delta = self._centerline.signed_ds(self._last.s, proj.s)
        self._progress += delta
        self._last = proj
        self._last_xy = (x, y)
        laps = max(0, math.floor(self._progress / self._centerline.length))
        return ProgressStep(
            delta_s=delta, progress=self._progress, laps_completed=laps, projection=proj
        )
