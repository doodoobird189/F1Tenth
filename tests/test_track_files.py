"""Unit tests for track download and lookup. No network: the downloader is injected."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from f1tenth_rl.track_files import TrackDataError, fetch_tracks, get_track, list_tracks

COMMIT = "abc123"


def _make_archive(files: dict[str, bytes], top: str = "f1tenth_racetracks-abc123") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel, content in files.items():
            info = tarfile.TarInfo(f"{top}/{rel}" if top else rel)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def _track_files(
    name: str, folder: str | None = None, *, raceline: bool = True
) -> dict[str, bytes]:
    folder = folder or name
    files = {
        f"{folder}/{name}_map.yaml": b"image: x.png\n",
        f"{folder}/{name}_map.png": b"png",
        f"{folder}/{name}_centerline.csv": b"# x_m,y_m,w_tr_right_m,w_tr_left_m\n0,0,1,1\n",
    }
    if raceline:
        files[f"{folder}/{name}_raceline.csv"] = b"# header\n0;0;0;0;0;0;0\n"
    return files


class FakeDownloader:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.calls = 0

    def __call__(self, url: str) -> bytes:
        self.calls += 1
        return self.payload


def _fetch(dest: Path, payload: bytes, *, force: bool = False) -> FakeDownloader:
    downloader = FakeDownloader(payload)
    fetch_tracks(
        dest,
        download=downloader,
        url="https://example.invalid/tracks.tar.gz",
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        commit=COMMIT,
        force=force,
    )
    return downloader


def test_fetch_extracts_and_marks_commit(tmp_path: Path) -> None:
    dest = tmp_path / "tracks"
    _fetch(dest, _make_archive(_track_files("Spielberg")))

    assert (dest / "Spielberg" / "Spielberg_centerline.csv").is_file()
    assert (dest / ".commit").read_text().strip() == COMMIT


def test_fetch_is_idempotent(tmp_path: Path) -> None:
    dest = tmp_path / "tracks"
    payload = _make_archive(_track_files("Spielberg"))
    _fetch(dest, payload)

    second = _fetch(dest, payload)

    assert second.calls == 0


def test_force_downloads_again(tmp_path: Path) -> None:
    dest = tmp_path / "tracks"
    payload = _make_archive(_track_files("Spielberg"))
    _fetch(dest, payload)

    second = _fetch(dest, payload, force=True)

    assert second.calls == 1


def test_checksum_mismatch_raises_and_leaves_no_files(tmp_path: Path) -> None:
    dest = tmp_path / "tracks"
    payload = _make_archive(_track_files("Spielberg"))

    with pytest.raises(TrackDataError, match="Checksum mismatch"):
        fetch_tracks(
            dest,
            download=FakeDownloader(payload),
            url="https://example.invalid/t.tar.gz",
            expected_sha256="0" * 64,
            commit=COMMIT,
        )
    assert not dest.exists()


def test_path_traversal_in_archive_is_rejected(tmp_path: Path) -> None:
    dest = tmp_path / "tracks"
    payload = _make_archive({"../escape.txt": b"x"}, top="")

    with pytest.raises(tarfile.FilterError):
        _fetch(dest, payload)
    assert not (tmp_path / "escape.txt").exists()


def test_list_tracks_uses_file_prefix_and_skips_incomplete(tmp_path: Path) -> None:
    dest = tmp_path / "tracks"
    files = {
        **_track_files("MexicoCity", folder="Mexico City"),
        **_track_files("Spielberg"),
        **_track_files("Shanghai", raceline=False),
    }
    _fetch(dest, _make_archive(files))

    names = [t.name for t in list_tracks(dest)]

    assert names == ["MexicoCity", "Spielberg"]


def test_get_track_unknown_name_lists_available(tmp_path: Path) -> None:
    dest = tmp_path / "tracks"
    _fetch(dest, _make_archive(_track_files("Spielberg")))

    with pytest.raises(TrackDataError, match="Spielberg"):
        get_track("Monaco", dest)


def test_missing_track_dir_explains_how_to_fetch(tmp_path: Path) -> None:
    with pytest.raises(TrackDataError, match=r"python -m f1tenth_rl\.track_files"):
        list_tracks(tmp_path / "does-not-exist")
