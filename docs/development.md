# Development (v2)

The code lives in `src/f1tenth_rl/`. The original v1 code is archived at the git tag `v1-thesis`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 automatically.

```bash
uv sync                                  # create .venv and install pinned dependencies
uv run python -m f1tenth_rl.track_files  # download track files into data/tracks/ (~4 MB, once)
```

## Checks (the same ones CI runs)

```bash
uv run ruff check          # lint
uv run ruff format --check # formatting (run `uv run ruff format` to fix)
uv run pyright             # type check: strict for src/, standard for tests/
uv run pytest              # tests; any unexpected warning fails the run
```

## Experiments

```bash
# Tune a baseline on the validation tracks (Sepang, Austin); writes configs/baselines/<name>.yaml
# and a full trial log under results/tuning/ (gitignored).
uv run f1tenth-rl tune pure_pursuit --budget 128 --starts 3 --workers 6
uv run f1tenth-rl tune follow_the_gap --budget 128 --starts 3 --workers 6
```

Training runs are long, so launch them detached and pinned to a commit:

```bash
# <name> <steps> <parallel> <algo:seed>...; output in runs/<name>/
scripts/run_experiment.sh pilot 300000 2 td3:0 sac:0
tail -f runs/pilot/logs/scheduler.log
# After a crash or reboot, run the same command again: unfinished runs resume from their last
# checkpoint (every 25k steps), using the experiment's
# original commit and finished runs are skipped.
```

A single run can also be started in the foreground with `uv run f1tenth-rl train sac --seed 0`.

## Layout

| Path | What |
|---|---|
| `src/f1tenth_rl/track_files.py` | Download and locate track files |
| `src/f1tenth_rl/track.py` | Centre-line geometry, net progress, lap counting |
| `src/f1tenth_rl/env/` | `RacingEnv` (Gymnasium) and its config, actions, observation, reward |
| `src/f1tenth_rl/env/simulator.py` | The only module that touches the untyped simulator |
| `src/f1tenth_rl/splits.py` | The fixed train / validation / test track split (test access guarded) |
| `src/f1tenth_rl/raceline.py` | Race lines, blending towards the centre line, curvature speed profiles |
| `src/f1tenth_rl/controllers/` | `Controller` protocol, Pure Pursuit, Follow-the-Gap |
| `src/f1tenth_rl/evaluation/` | Reproducible evaluation runner (paired start poses, measured metrics) |
| `src/f1tenth_rl/baselines.py`, `tuning.py` | Build baselines by name; random-search tuning |
| `src/f1tenth_rl/cli.py` | `f1tenth-rl` command-line entry point |
| `src/f1tenth_rl/final_eval.py`, `publish.py` | Final held-out evaluation; publishing results into the README |
| `docs/results/` | Published final reports (generated, committed) |
| `configs/baselines/` | Tuned baseline parameters (committed, with provenance) |
| `src/f1tenth_rl/agents/` | SB3 TD3/SAC: config, resumable training, policy as a Controller |
| `scripts/run_experiment.sh` | Detached, resumable, commit-pinned launcher for training runs |
| `tests/` | Unit tests and simulator smoke tests |
| `third_party/f110_gym/` | Vendored simulator core, unmodified (see `VENDORED.md`) |
| `data/tracks/` | Downloaded track files (gitignored, GPL-3.0) |
| `docs/decisions/` | Architecture decision records |
