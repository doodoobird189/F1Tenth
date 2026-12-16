"""Tests for centre-line geometry and lap progress."""

from __future__ import annotations

import math

import numpy as np
import pytest

from f1tenth_rl.track import Centerline, ProgressTracker
from f1tenth_rl.track_files import TrackDataError, TrackFiles, list_tracks

# ------------------------------------------------------------------ synthetic tracks


def circle(radius: float = 10.0, n: int = 400) -> Centerline:
    """Counter-clockwise circle starting at (radius, 0)."""
    theta = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    return Centerline.from_points(np.column_stack([radius * np.cos(theta), radius * np.sin(theta)]))


def stadium(straight: float = 20.0, gap: float = 1.2, n_arc: int = 40) -> Centerline:
    """Counter-clockwise stadium: bottom straight heading +x at y=0, top straight at y=gap.

    The two straights are only ``gap`` metres apart but half a lap apart along the track, which
    is the situation where a global nearest-point search picks the wrong section.
    """
    r = gap / 2
    xs = np.linspace(0.0, straight, 80, endpoint=False)
    bottom = np.column_stack([xs, np.zeros_like(xs)])
    a1 = np.linspace(-math.pi / 2, math.pi / 2, n_arc, endpoint=False)
    right_arc = np.column_stack([straight + r * np.cos(a1), r + r * np.sin(a1)])
    top = np.column_stack([straight - xs, np.full_like(xs, gap)])
    a2 = np.linspace(math.pi / 2, 3 * math.pi / 2, n_arc, endpoint=False)
    left_arc = np.column_stack([r * np.cos(a2), r + r * np.sin(a2)])
    return Centerline.from_points(np.vstack([bottom, right_arc, top, left_arc]))


def angle_diff(a: float, b: float) -> float:
    """Smallest signed difference between two angles, in [-pi, pi)."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def walk(cl: Centerline, s_start: float, distance: float, step: float = 0.2):
    """Positions along the centre line from s_start, moving `distance` (negative = backwards)."""
    n = max(1, round(abs(distance) / step))
    for s in np.linspace(s_start, s_start + distance, n + 1)[1:]:
        x, y, _ = cl.pose_at(float(s))
        yield x, y


# ------------------------------------------------------------------ construction


def test_closing_duplicate_vertex_is_dropped() -> None:
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)

    cl = Centerline.from_points(square)

    assert cl.num_segments == 4
    assert cl.length == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("points", "message"),
    [
        (np.zeros((2, 2)), "at least 3"),
        (np.array([[0, 0], [1, 0], [1, 0], [0, 0]], dtype=float), "at least 3"),
        (np.zeros((5, 3)), "shape"),
        (np.array([[0, 0], [1, 0], [np.nan, 1]]), "non-finite"),
    ],
)
def test_invalid_centerline_is_rejected(points: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Centerline.from_points(points)


def test_negative_width_is_rejected() -> None:
    pts = np.array([[0, 0], [1, 0], [1, 1]], dtype=float)
    with pytest.raises(ValueError, match="non-negative"):
        Centerline.from_points(pts, width_right=np.array([1.0, -1.0, 1.0]))


# ------------------------------------------------------------------ geometry


def test_projection_gives_arc_length_and_signed_offset() -> None:
    cl = circle(radius=10.0)
    angle = 1.0

    outside = cl.project(10.5 * math.cos(angle), 10.5 * math.sin(angle))
    inside = cl.project(9.5 * math.cos(angle), 9.5 * math.sin(angle))

    # Arc length on the inscribed polygon is slightly shorter than on the true circle.
    assert outside.s == pytest.approx(10.0 * angle, rel=1e-3)
    # Counter-clockwise driving: the outside of the circle is on the right.
    assert outside.lateral_offset == pytest.approx(-0.5, abs=1e-3)
    assert inside.lateral_offset == pytest.approx(0.5, abs=1e-3)
    assert outside.heading == pytest.approx(angle + math.pi / 2, abs=0.02)


def test_pose_at_wraps_and_points_along_track() -> None:
    cl = circle(radius=10.0)
    # Just past a quarter lap. Not exactly on a vertex, where heading switches segments.
    s = cl.length / 4 + 0.05

    x, y, yaw = cl.pose_at(s)
    x2, y2, yaw2 = cl.pose_at(s + 3 * cl.length)

    assert (x, y) == pytest.approx((-0.05, 10.0), abs=1e-3)
    assert angle_diff(yaw, math.pi) == pytest.approx(0.0, abs=0.02)
    assert (x2, y2) == pytest.approx((x, y), abs=1e-9)
    assert angle_diff(yaw2, yaw) == pytest.approx(0.0, abs=1e-9)


def test_signed_ds_is_positive_forward_across_start_line() -> None:
    cl = circle()

    assert cl.signed_ds(cl.length - 0.1, 0.1) == pytest.approx(0.2)
    assert cl.signed_ds(0.1, cl.length - 0.1) == pytest.approx(-0.2)


# ------------------------------------------------------------------ progress and laps


def test_full_lap_from_arbitrary_spawn_counts_one_lap() -> None:
    cl = circle()
    tracker = ProgressTracker(cl)
    s0 = 23.0
    tracker.reset(*cl.pose_at(s0)[:2], s_hint=s0)

    steps = [tracker.update(x, y) for x, y in walk(cl, s0, cl.length + 1.0)]

    assert steps[-1].laps_completed == 1
    assert steps[-1].progress == pytest.approx(cl.length + 1.0, abs=1e-6)
    assert all(step.delta_s > 0 for step in steps)


def test_lap_is_not_complete_until_net_progress_reaches_track_length() -> None:
    cl = circle()
    tracker = ProgressTracker(cl)
    tracker.reset(*cl.pose_at(0.0)[:2])

    steps = [tracker.update(x, y) for x, y in walk(cl, 0.0, cl.length - 0.5)]

    assert steps[-1].laps_completed == 0


def test_driving_backwards_gives_negative_progress_and_no_laps() -> None:
    cl = circle()
    tracker = ProgressTracker(cl)
    tracker.reset(*cl.pose_at(5.0)[:2])

    steps = [tracker.update(x, y) for x, y in walk(cl, 5.0, -(cl.length + 1.0))]

    assert steps[-1].progress == pytest.approx(-(cl.length + 1.0), abs=1e-6)
    assert steps[-1].laps_completed == 0
    assert all(step.delta_s < 0 for step in steps)


def test_rocking_across_start_line_cannot_farm_laps() -> None:
    cl = circle()
    tracker = ProgressTracker(cl)
    s0 = cl.length - 0.5
    tracker.reset(*cl.pose_at(s0)[:2], s_hint=s0)

    last = None
    for _ in range(50):
        for x, y in walk(cl, s0, 1.0):
            last = tracker.update(x, y)
        for x, y in walk(cl, s0 + 1.0, -1.0):
            last = tracker.update(x, y)

    assert last is not None
    assert last.laps_completed == 0
    assert last.progress == pytest.approx(0.0, abs=1e-6)


def test_weaving_sideways_makes_no_progress() -> None:
    cl = circle(radius=10.0)
    tracker = ProgressTracker(cl)
    angle = 0.5
    tracker.reset(10.0 * math.cos(angle), 10.0 * math.sin(angle))

    steps = [tracker.update(r * math.cos(angle), r * math.sin(angle)) for r in [9.2, 10.8] * 20]

    # On a polygon a radial line is not exactly normal to the segment, so inside and outside
    # points project a few millimetres apart. What matters is that weaving never accumulates.
    assert abs(steps[-1].progress) < 0.01
    assert steps[-1].progress == pytest.approx(steps[1].progress, abs=1e-12)


def test_local_window_prevents_jumping_to_nearby_section() -> None:
    cl = stadium(gap=1.2)
    tracker = ProgressTracker(cl)
    # Drive along the bottom straight, 0.7 m left of it: 0.5 m from the top straight.
    y_offset = 0.7
    tracker.reset(8.0, y_offset, s_hint=8.0)

    global_proj = cl.project(10.0, y_offset)
    steps = [tracker.update(float(x), y_offset) for x in np.arange(8.2, 17.8, 0.2)]

    # A global search snaps to the top straight, which runs the opposite way...
    assert global_proj.heading == pytest.approx(math.pi, abs=1e-6)
    # ...but the tracker stays on the bottom straight and counts forward progress.
    assert all(step.delta_s == pytest.approx(0.2, abs=1e-6) for step in steps)
    assert all(step.projection.lateral_offset == pytest.approx(y_offset) for step in steps)


def test_reset_without_hint_can_snap_to_nearby_section() -> None:
    """Documents why spawn code must pass s_hint: a hint-free reset searches globally."""
    cl = stadium(gap=1.2)

    with_hint = ProgressTracker(cl).reset(8.0, 0.7, s_hint=8.0)
    without_hint = ProgressTracker(cl).reset(8.0, 0.7)

    assert with_hint.heading == pytest.approx(0.0, abs=1e-6)
    assert without_hint.heading == pytest.approx(math.pi, abs=1e-6)


def test_window_is_local_in_arc_length_despite_uneven_segments() -> None:
    cl = stadium(gap=1.2)  # 5 cm segments in the end arcs, 25 cm on the straights
    seg = cl.segment_at(10.0)  # middle of the bottom straight

    window = cl.window(seg, half_width_m=5.0)
    offsets = [cl.signed_ds(10.0, float(cl.s_vertices[i])) for i in window]

    assert min(offsets) >= -5.5
    assert max(offsets) <= 5.5
    assert seg in window


def test_driving_far_off_the_centre_line_is_not_a_teleport() -> None:
    """Regression: the tracker used to raise once the car was more than the window (2 m) from
    the centre line, but maps have drivable space beyond the nominal track width."""
    cl = circle(radius=20.0)
    tracker = ProgressTracker(cl)
    angle = 0.5
    tracker.reset(20.0 * math.cos(angle), 20.0 * math.sin(angle))

    # Drift outwards to 3 m off-centre in small steps, then continue along the track.
    for r in np.linspace(20.0, 23.0, 16)[1:]:
        tracker.update(r * math.cos(angle), r * math.sin(angle))
    step = None
    for a in np.linspace(angle, angle + 0.2, 11)[1:]:
        step = tracker.update(23.0 * math.cos(a), 23.0 * math.sin(a))

    assert step is not None
    assert step.projection.lateral_offset == pytest.approx(-3.0, abs=0.05)
    assert step.progress > 3.5  # ~0.2 rad of arc on the 20 m centre line, plus the drift offset


def test_update_before_reset_raises() -> None:
    with pytest.raises(RuntimeError, match="before reset"):
        ProgressTracker(circle()).update(10.0, 0.0)


def test_teleport_without_reset_raises() -> None:
    cl = circle(radius=10.0)
    tracker = ProgressTracker(cl)
    tracker.reset(10.0, 0.0)

    with pytest.raises(RuntimeError, match="teleport"):
        tracker.update(-10.0, 0.0)


def test_window_must_be_small_relative_to_track() -> None:
    with pytest.raises(ValueError, match="well below"):
        ProgressTracker(circle(radius=1.0), window_m=2.0)


# ------------------------------------------------------------------ real tracks


@pytest.fixture(scope="module")
def real_tracks() -> list[TrackFiles]:
    try:
        return list_tracks()
    except TrackDataError as exc:
        pytest.fail(f"{exc}\nDownload the tracks with: python -m f1tenth_rl.track_files")


def test_real_tracks_load_with_plausible_geometry(real_tracks: list[TrackFiles]) -> None:
    assert len(real_tracks) >= 20
    for track in real_tracks:
        cl = Centerline.from_csv(track.centerline)
        assert 200.0 < cl.length < 700.0, track.name
        assert np.all(cl.width_left > 0) and np.all(cl.width_right > 0), track.name

        vertices = [cl.project(float(x), float(y)) for x, y in cl.points[::25]]
        assert [p.s for p in vertices] == pytest.approx(list(cl.s_vertices[::25]), abs=1e-6)
        assert max(abs(p.lateral_offset) for p in vertices) < 1e-9, track.name


def test_following_each_real_centerline_completes_exactly_one_lap(
    real_tracks: list[TrackFiles],
) -> None:
    for track in real_tracks:
        cl = Centerline.from_csv(track.centerline)
        tracker = ProgressTracker(cl)
        s0 = 0.37 * cl.length  # arbitrary spawn, not at the start line
        tracker.reset(*cl.pose_at(s0)[:2], s_hint=s0)

        steps = [tracker.update(x, y) for x, y in walk(cl, s0, cl.length + 2.0, step=0.4)]

        assert steps[-1].laps_completed == 1, track.name
        assert steps[-1].progress == pytest.approx(cl.length + 2.0, abs=1e-3), track.name
        assert min(s.delta_s for s in steps) > 0, track.name
