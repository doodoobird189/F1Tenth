# 0005. Vendor the simulator core unmodified, download tracks at a pinned commit

- **Status:** accepted
- **Date:** 2026-12-16

## Context

v1 shipped a full copy of `f1tenth_gym` with a hand-made patch to the gymnasium API. Diffing it
against upstream `main` (commit `4fdb9c7`) showed:

- **Physics, LiDAR and collision files are identical to upstream.** Only `f110_env.py` and
  `__init__.py` were changed.
- **The patch declared the wrong observation space** (1081 beams; the simulator returns 1080). It
  always returned `truncated=False` and fell back to a hard-coded "Vegas map" pose when no pose was
  given.
- **Stray pip output files** (`=0.55.2` and similar) were committed alongside it.

Upstream itself cannot be installed on Python 3.12: `main` pins `gym==0.19` and `numpy<=1.22`. The
`v1.0.0` branch is a large unreleased rewrite, last touched 2024-09.

The tracks come from `f1tenth/f1tenth_racetracks`, which is **GPL-3.0**. This repository is MIT.

## Decision

- **Vendor only the four simulator core files**, byte-for-byte unmodified, as a separate local
  package `third_party/f110_gym` (MIT, with upstream licence, commit and file hashes recorded in
  `VENDORED.md`).
- **Do not vendor `F110Env`.** Our own Gymnasium environment (step 4) wraps `Simulator` directly
  and owns the API: observation and action spaces, `terminated` vs `truncated`, resets.
- **Download the tracks** with `python -m f1tenth_rl.track_files`:
  - a pinned commit (`b95c4ef`) and SHA-256 checksum
  - extraction with tarfile's `data` filter, then an atomic move into place
  - target `data/tracks/` (gitignored); CI caches it

## Alternatives considered

- **Keep v1's patched copy.** Rejected: its API layer is wrong in ways that matter for RL
  (truncation), and it mixes our edits with upstream code.
- **Upstream `v1.0.0` branch.** Rejected: unreleased, stale, and a different simulator from the one
  v1 used, so results would not be comparable.
- **Commit the track files.** Rejected: it would put GPL-3.0 files inside an MIT package. A pinned,
  verified download is just as reproducible.
- **Git submodule for tracks.** Rejected: submodules are easy to get wrong, and v1 already had a
  broken one.

## Consequences

- The simulator's numerical behaviour is unchanged from v1, but bypassing the patched `F110Env`
  changes the episode API. That is intended; the new env is designed and tested in step 4.
- Running the tests or training needs one network download (~4 MB) per machine.
- If GitHub ever changes how it builds archives, the checksum check fails loudly; the fix is to
  update the checksum after verifying the files.
- Upstream behaviour to design around in step 4:
  - `linear_vels_y` is always 0, so v1's lateral-drift penalty was inert.
  - Steering saturates at ±0.4189 rad, so v1's ±0.8 action range had a dead zone.
