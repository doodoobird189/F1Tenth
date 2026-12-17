# 0007. Baseline tuning protocol, PyTorch build, and run hygiene

- **Status:** accepted
- **Date:** 2026-12-16

## Context

The baselines need tuning with an equal, documented budget on the validation tracks (0003, 0006).
Setting this up surfaced three practical problems:

- **PyTorch build selection.** Separate `cpu` and `cu128` extras worked with `uv sync --extra
  cu128`, but any later `uv run` without the extra silently re-synced the default PyPI build.
  Switching builds also deleted shared CUDA library files, because CUDA 12 and 13 packages install
  into the same `nvidia/` folders.
- **Provenance stamped at the end of a run.** The tuning CLI first read the git revision when it
  finished. A clean run was then labelled `-dirty`: by that time the run's own output files (and,
  once, my concurrent edits) had changed the tree.
- **Code changing under a running experiment.** Tuning runs two commands in sequence and starts
  worker processes with `spawn`, so code edited during a run can be imported by a later process.
  A `uv sync` during a run once replaced installed packages underneath it.

## Decision

**Tuning protocol:**

- Random search, seeded (seed 0), with **128 configurations per baseline**. Candidate 0 is always
  the default parameters.
- Each configuration runs 3 stratified starts on each validation track (Austin, Sepang), so 6 laps.
- Ranking: completion rate first, then mean lap time over completed laps (shared
  `evaluation.summarise`).
- Search spaces live in `tuning.SEARCH_SPACES`. If a winner lands within 5% of a range boundary,
  widen that range and rerun. This happened once: Follow-the-Gap's `steer_gain` winner was 0.53
  with a 0.5 bound, so the range was widened to [0.2, 2.0] and the budget raised from 64 to 128
  for both baselines.

**PyTorch:** on Linux, torch always comes from the PyTorch cu128 index. There are no extras; the
same build runs on CPU-only machines such as CI.

**Run hygiene:**

- Provenance (git revision, library versions) is recorded at the start of a run.
- "Dirty" means tracked files were modified; untracked files do not count, as with
  `git describe --dirty`.
- Do not edit tracked files or touch the virtualenv while a multi-process or multi-command
  experiment runs.
- Long runs (RL pilot and full experiment) run from a separate git worktree checked out at the
  commit, writing results back to the main repository.

## Alternatives considered

- **Keep `cpu`/`cu128` extras.** Rejected: one forgotten flag silently changes the build.
- **Optuna or Bayesian optimisation for tuning.** Rejected for now: a new dependency, and with
  equal budgets random search is a standard, easily explained baseline-tuning method.
- **Record provenance at the end and treat any change as dirty.** Rejected: the run's own outputs
  always change the tree.

## Consequences

- Two independent 64-configuration runs produced identical winners and scores, so tuning is
  deterministic end to end.
- CI downloads the CUDA build of torch (larger, but cached).

## Results (validation tracks, 6 laps per configuration)

| | Pure Pursuit | Follow-the-Gap |
|---|---|---|
| Configs with 100% completion | 13 / 128 | 54 / 128 |
| Best: completion, mean lap | 100%, 66.36 s | 100%, 59.48 s |
| Rank of the default parameters | 12 | 25 |
| Git revision of the run | `cb01900` (clean) | `6e2df51` (clean) |

Follow-the-Gap's winner has `ahead_half_angle` = 2.35°, near its 1.5° lower bound. This is a
physical limit, not an artefact: with LiDAR blocks centred at ±1.25° and ±3.74°, any value between
1.25° and 3.74° selects the same two central blocks, so no narrower "ahead" sector exists.

**Observations:**

- The sensor-only Follow-the-Gap is faster than the map-based Pure Pursuit on validation. Pure
  Pursuit configurations with higher cornering limits mostly crash, while the best Follow-the-Gap
  configurations hold a near-constant high target speed. This fits the harsh speed controller
  noted in 0006: smooth, rarely changing speed targets are rewarded.
- Random search noise is about 2% here. Widening one parameter's range changes that parameter's
  samples, so the best 64-configuration Follow-the-Gap candidate (58.86 s) and the best
  128-configuration candidate (59.48 s) differ.
