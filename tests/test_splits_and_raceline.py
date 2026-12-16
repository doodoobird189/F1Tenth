"""Tests for the track split, race-line loading and curvature-based speed profiles."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from f1tenth_rl.raceline import RaceLine, curvature_speed_profile, path_curvature
from f1tenth_rl.splits import TRACK_SPLIT, TestSetAccessError, TrackSplit
from f1tenth_rl.track import Centerline
from f1tenth_rl.track_files import TrackDataError, get_track, list_tracks

# ------------------------------------------------------------------ split


def test_split_partitions_every_downloaded_track() -> None:
    try:
        available = {t.name for t in list_tracks()}
    except TrackDataError as exc:
        pytest.fail(f"{exc}\nDownload the tracks with: python -m f1tenth_rl.track_files")
    assert available == TRACK_SPLIT.all_tracks


def test_split_sizes_and_known_members() -> None:
    assert len(TRACK_SPLIT.tracks("train")) == 15
    assert set(TRACK_SPLIT.tracks("validation")) == {"Austin", "Sepang"}
    assert set(TRACK_SPLIT.tracks("test", allow_test=True)) == {
        "BrandsHatch",
        "Nuerburgring",
        "Spielberg",
        "YasMarina",
    }
    assert "IMS" in TRACK_SPLIT.tracks("train")  # the trivial oval is never a test track


def test_test_tracks_require_explicit_permission() -> None:
    with pytest.raises(TestSetAccessError, match="final evaluation"):
        TRACK_SPLIT.tracks("test")


def test_overlapping_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="more than one split"):
        TrackSplit(train=("A", "B"), validation=("B",), test=("C",))


# ------------------------------------------------------------------ race line


def _write_raceline(path: Path, rows: list[tuple[float, ...]]) -> Path:
    header = "# s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2\n"
    path.write_text(header + "".join(";".join(map(str, r)) + "\n" for r in rows))
    return path


def test_raceline_drops_closing_point_and_keeps_speeds_aligned(tmp_path: Path) -> None:
    rows = [
        (0, 0, 0, 0, 0, 5.0, 0),
        (1, 1, 0, 0, 0, 6.0, 0),
        (2, 1, 1, 0, 0, 7.0, 0),
        (3, 0, 1, 0, 0, 8.0, 0),
        (4, 0, 0, 0, 0, 5.0, 0),  # repeats the first point, as the real files do
    ]
    rl = RaceLine.from_csv(_write_raceline(tmp_path / "r.csv", rows))

    assert rl.path.num_segments == 4
    assert list(rl.speeds) == [5.0, 6.0, 7.0, 8.0]
    assert rl.speed_at(0.5) == pytest.approx(5.5)


def test_raceline_rejects_non_positive_speeds(tmp_path: Path) -> None:
    rows = [(0, 0, 0, 0, 0, 5.0, 0), (1, 1, 0, 0, 0, 0.0, 0), (2, 1, 1, 0, 0, 5.0, 0)]
    with pytest.raises(ValueError, match="positive"):
        RaceLine.from_csv(_write_raceline(tmp_path / "r.csv", rows))


def test_blend_interpolates_between_centerline_and_raceline() -> None:
    files = get_track("Catalunya")
    cl = Centerline.from_csv(files.centerline)
    rl = RaceLine.from_csv(files.raceline)

    def max_offset(line: RaceLine) -> float:
        return max(abs(cl.project(float(x), float(y)).lateral_offset) for x, y in line.path.points)

    full = max_offset(rl)
    assert max_offset(rl.blended_toward(cl, 0.0)) < 0.02
    assert max_offset(rl.blended_toward(cl, 0.5)) == pytest.approx(full / 2, abs=0.05)
    assert max_offset(rl.blended_toward(cl, 1.0)) == pytest.approx(full, abs=0.02)


# ------------------------------------------------------------------ speed profile


def _circle(radius: float, n: int = 400) -> Centerline:
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return Centerline.from_points(np.column_stack([radius * np.cos(t), radius * np.sin(t)]))


def test_curvature_of_circle_is_inverse_radius() -> None:
    assert path_curvature(_circle(5.0)) == pytest.approx(np.full(400, 0.2), rel=1e-3)


def test_speed_profile_respects_cornering_limit() -> None:
    v = curvature_speed_profile(
        _circle(5.0), max_lateral_accel=4.0, max_brake_decel=4.0, speed_max=8.0
    )
    assert v == pytest.approx(np.full(400, math.sqrt(4.0 / 0.2)), rel=1e-3)


def test_speed_profile_brakes_before_a_tight_corner() -> None:
    # Long straight along +x, then a tight 180-degree turn of radius 1 m, then back.
    straight = np.column_stack([np.linspace(0, 40, 200, endpoint=False), np.zeros(200)])
    a = np.linspace(-math.pi / 2, math.pi / 2, 60, endpoint=False)
    turn = np.column_stack([40 + np.cos(a), 1 + np.sin(a)])
    back = np.column_stack([np.linspace(40, 0, 200, endpoint=False), np.full(200, 2.0)])
    a2 = np.linspace(math.pi / 2, 3 * math.pi / 2, 60, endpoint=False)
    turn2 = np.column_stack([np.cos(a2), 1 + np.sin(a2)])
    path = Centerline.from_points(np.vstack([straight, turn, back, turn2]))

    v = curvature_speed_profile(path, max_lateral_accel=4.0, max_brake_decel=4.0, speed_max=8.0)

    corner_speed = math.sqrt(4.0 / 1.0)
    assert v[230] == pytest.approx(corner_speed, rel=0.1)  # in the turn
    assert v[100] == pytest.approx(8.0)  # mid-straight: flat out
    assert v[185] < 6.0  # already braking on the approach
    # Braking invariant at every vertex: never faster than braking at 4 m/s^2 can shed by the
    # next vertex.
    nxt = np.roll(v, -1)
    assert np.all(v <= np.sqrt(nxt**2 + 2 * 4.0 * path.segment_lengths) + 1e-9)
