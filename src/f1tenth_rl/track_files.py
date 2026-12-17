"""Download and locate F1TENTH race track files (occupancy map, centre line, race line).

The tracks come from https://github.com/f1tenth/f1tenth_racetracks, which is GPL-3.0 licensed. To
keep that licence separate from this MIT-licensed package, the files are downloaded at a pinned
commit and verified against a SHA-256 checksum instead of being committed.

Usage::

    python -m f1tenth_rl.track_files          # download into data/tracks/ (idempotent)
    F1TENTH_TRACKS_DIR=/some/dir python -m f1tenth_rl.track_files
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

TRACKS_COMMIT = "b95c4eff766f6367d66b310ea20cd2c9563712c0"
TRACKS_SHA256 = "a38dcc6852a718efbd97b73d927a963ea1a9e1d9c869767112b481db9122a0e3"
TRACKS_URL = f"https://codeload.github.com/f1tenth/f1tenth_racetracks/tar.gz/{TRACKS_COMMIT}"

TRACKS_DIR_ENV = "F1TENTH_TRACKS_DIR"
_COMMIT_MARKER = ".commit"
_DOWNLOAD_TIMEOUT_S = 60

# src/f1tenth_rl/track_files.py -> repository root. Valid for the editable install used in
# development; set F1TENTH_TRACKS_DIR when running from an installed wheel.
_REPO_ROOT = Path(__file__).resolve().parents[2]

Downloader = Callable[[str], bytes]


class TrackDataError(RuntimeError):
    """Raised when track files are missing, incomplete, or fail verification."""


@dataclass(frozen=True)
class TrackFiles:
    """Paths to the files that describe one track."""

    name: str
    map_yaml: Path
    """Map metadata (resolution, origin). The image sits next to it with the same stem."""
    map_image: Path
    centerline: Path
    """CSV: x_m, y_m, w_tr_right_m, w_tr_left_m."""
    raceline: Path
    """CSV (semicolon-separated): s_m, x_m, y_m, psi_rad, kappa_radpm, vx_mps, ax_mps2."""


def default_tracks_dir() -> Path:
    """Where tracks live: ``$F1TENTH_TRACKS_DIR`` if set, else ``<repo>/data/tracks``."""
    override = os.environ.get(TRACKS_DIR_ENV)
    return Path(override) if override else _REPO_ROOT / "data" / "tracks"


def _download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS download URL: {url}")
    with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_S) as response:
        data: bytes = response.read()
    return data


def fetch_tracks(
    dest: Path | None = None,
    *,
    force: bool = False,
    download: Downloader = _download,
    url: str = TRACKS_URL,
    expected_sha256: str = TRACKS_SHA256,
    commit: str = TRACKS_COMMIT,
) -> Path:
    """Download the pinned track archive, verify it, and extract it to ``dest``.

    Idempotent: if ``dest`` already holds this commit, nothing is downloaded. Extraction goes to
    a temporary directory first and is moved into place only after it succeeds, so an
    interrupted run never leaves a half-populated ``dest``.

    Returns:
        The directory containing one sub-directory per track.

    Raises:
        TrackDataError: if the checksum does not match or the archive layout is unexpected.
    """
    dest = dest if dest is not None else default_tracks_dir()
    marker = dest / _COMMIT_MARKER
    if not force and marker.is_file() and marker.read_text().strip() == commit:
        return dest

    archive = download(url)
    actual = hashlib.sha256(archive).hexdigest()
    if actual != expected_sha256:
        raise TrackDataError(
            f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}. "
            "The download may be corrupt, or GitHub may have changed how it builds archives."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        tmp_path = Path(tmp)
        archive_path = tmp_path / "tracks.tar.gz"
        archive_path.write_bytes(archive)
        extract_dir = tmp_path / "extract"
        with tarfile.open(archive_path, "r:gz") as tar:
            # The "data" filter rejects absolute paths, ".." traversal, links pointing outside
            # the target, and device files.
            tar.extractall(extract_dir, filter="data")

        roots = [p for p in extract_dir.iterdir() if p.is_dir()]
        if len(roots) != 1:
            raise TrackDataError(f"Expected one top-level folder in archive, found {len(roots)}")
        (roots[0] / _COMMIT_MARKER).write_text(commit + "\n")

        if dest.exists():
            shutil.rmtree(dest)
        roots[0].rename(dest)
    return dest


def _track_from_map_yaml(map_yaml: Path) -> TrackFiles | None:
    """Build a TrackFiles if every expected file exists next to ``map_yaml``."""
    name = map_yaml.name.removesuffix("_map.yaml")
    folder = map_yaml.parent
    files = TrackFiles(
        name=name,
        map_yaml=map_yaml,
        map_image=folder / f"{name}_map.png",
        centerline=folder / f"{name}_centerline.csv",
        raceline=folder / f"{name}_raceline.csv",
    )
    required = (files.map_image, files.centerline, files.raceline)
    return files if all(p.is_file() for p in required) else None


def list_tracks(root: Path | None = None) -> list[TrackFiles]:
    """All complete tracks under ``root`` (map, centre line and race line all present), by name.

    Track names come from file prefixes, not folder names (upstream stores ``MexicoCity_*``
    files in a folder called ``Mexico City``).
    """
    root = root if root is not None else default_tracks_dir()
    if not root.is_dir():
        raise TrackDataError(
            f"No track directory at {root}. Run `python -m f1tenth_rl.track_files` first."
        )
    tracks = (_track_from_map_yaml(p) for p in root.glob("*/*_map.yaml"))
    return sorted((t for t in tracks if t is not None), key=lambda t: t.name)


def get_track(name: str, root: Path | None = None) -> TrackFiles:
    """Look up one track by name, e.g. ``"Spielberg"``."""
    tracks = {t.name: t for t in list_tracks(root)}
    if name not in tracks:
        raise TrackDataError(f"Unknown or incomplete track {name!r}. Available: {sorted(tracks)}")
    return tracks[name]


def main() -> None:
    dest = fetch_tracks()
    names = [t.name for t in list_tracks(dest)]
    print(f"{len(names)} complete tracks in {dest}:")
    print(", ".join(names))


if __name__ == "__main__":
    main()
