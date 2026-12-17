"""Record what produced a result: code revision and library versions.

Capture these at the **start** of a run. Recording them at the end can stamp a result with code
that was edited while it ran (this happened once during baseline tuning).
"""

from __future__ import annotations

import platform
import subprocess
from importlib import metadata


def git_revision() -> str:
    """Current commit, suffixed with ``-dirty`` if tracked files have uncommitted changes.

    Untracked files are ignored, as ``git describe --dirty`` does: a run's own outputs (e.g.
    tuned YAML files) are untracked and must not mark the next run as dirty.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def library_versions() -> dict[str, str]:
    """Versions of the libraries that determine numerical results."""
    versions = {"python": platform.python_version()}
    for package in ("numpy", "numba", "torch", "stable-baselines3", "gymnasium"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions
