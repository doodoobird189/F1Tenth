# Vendored: F1TENTH gym simulator core

- **Upstream:** https://github.com/f1tenth/f1tenth_gym
- **Commit:** `4fdb9c7` on `main` (2025-06-09, "Merge pull request #144 from Carperis/sam_fix_lidar_pos")
- **License:** MIT (see `LICENSE`, copied from upstream)

## What is included

These four files are copied **byte-for-byte unmodified** from `gym/f110_gym/envs/` at that commit:

| File | SHA-256 |
|---|---|
| `base_classes.py` | `8f198397851c5eebfa27562b8d56222e4cc4731eac92344a5128695ffd3b53f6` |
| `dynamic_models.py` | `e9bebc447179163c11d536228c29a5cc155b6d9916f06e5ad2358259d03af6f6` |
| `laser_models.py` | `0130b9d354972fe2876666d6c0b801e9562e694d7f8011d63badd8471f605730` |
| `collision_models.py` | `8f41130beab646d45eee6f79cd7e549b9c9732ca4ef7290d479871f77449ef02` |

Both `__init__.py` files are new, minimal, and import nothing.

## What is deliberately left out

- **`f110_env.py` (`F110Env`) and `rendering.py`.** They depend on `gym==0.19` and
  `numpy<=1.22`, which do not install on Python 3.12. The project's own Gymnasium environment
  wraps `Simulator` instead.
- **Maps.** Track files come from `f1tenth/f1tenth_racetracks` (GPL-3.0) and are downloaded at a
  pinned commit by `python -m f1tenth_rl.track_files`, never committed.

## Why vendor instead of depending on upstream

Upstream `main` pins `gym==0.19` and `numpy<=1.22`, so it cannot be installed as a dependency on a
modern Python. The `v1.0.0` branch is a large unreleased rewrite, last updated 2024-09. See
`docs/decisions/0005-simulator-and-track-data-sourcing.md`.

## Known upstream behaviour to keep in mind

- `Simulator.step` always reports `linear_vels_y` as `0.0`.
- Steering angle saturates at `params["s_max"]` (0.4189 rad by default). Larger commands have no
  additional effect.

## Updating

Copy the four files from a newer upstream commit, then update the commit, the hashes above and the
version label in `pyproject.toml`. Run the test suite. Do not edit the files in place; if a fix is
needed, wrap it in `f1tenth_rl`.
