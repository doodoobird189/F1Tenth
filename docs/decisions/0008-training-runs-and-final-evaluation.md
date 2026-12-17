# 0008. Training runs: isolation, resumability, throughput; final evaluation protocol

- **Status:** accepted
- **Date:** 2026-12-16

## Context

Running the first pilot surfaced four problems:

1. **Shared LiDAR map (bug).** The vendored `RaceCar.scan_simulator` is a class attribute, so all
   simulators in a process share one map. The validation env loaded its track, and the
   interrupted training episode then received LiDAR, and LiDAR-based collisions, from the
   validation map: errors up to 29 m per beam, on up to about 4% of transitions. Fixed in
   `env/simulator.py` with regression tests.
2. **Throughput far below the estimate in 0004.** SB3's per-step overhead is much larger than
   assumed, and every track switch re-processed the map (about 0.2 s). Measured on the laptop
   with nothing else running, after caching processed maps:

   | | Random warm-up | Learning |
   |---|---|---|
   | TD3 (GPU) | 341 steps/s | 191 steps/s |
   | SAC (GPU) | 333 steps/s | 114 steps/s |
   | SAC (CPU) | — | 58 steps/s (before the map cache) |

3. **Runs died with the session or the machine.** Background jobs were children of the agent's
   shell, and the machine restarted four times in one afternoon (orderly reboots, not crashes).
4. **Experiments pinned to HEAD.** Committing anything stranded an interrupted experiment.

## Decision

- **Process-wide map cache;** each simulator adapter re-installs its own map before every reset
  and step.
- **Resumable runs:** checkpoints (model, replay buffer, validation state) every 25k steps.
  `run_or_resume` is idempotent:
  - a finished run is skipped
  - a checkpointed run resumes, only with the same agent config and git revision
  - a leftover directory without a checkpoint is moved aside

  Resumed runs are not bit-identical to uninterrupted ones (RNG state is not restored), and
  every resume is logged in `resumes.jsonl`.
- **`scripts/run_experiment.sh`:** runs jobs N at a time, detached (`setsid nohup`), from a git
  worktree of the experiment's recorded commit. Re-running the same command resumes the
  experiment after a reboot.
- **Final evaluation** (`f1tenth-rl evaluate <experiment>`) is the one code path that reads the
  test split.
  - Controllers: both tuned baselines and every finished RL seed's validation-selected best
    checkpoint.
  - Protocol: 4 test tracks x 10 stratified starts, identical for every controller.
  - It refuses to overwrite existing results.
  - Primary metric: effective lap speed (track length / lap time, a crash counted as 0), plus
    completion rate and lap time. Reported as IQM with stratified bootstrap 95% CIs and
    probability of improvement (0003).

## Alternatives considered

- **Restore the shared scanner only at reset.** Rejected: validation can interrupt a training
  episode mid-way, so the check must happen on every step. An identity check is negligible.
- **A job scheduler (e.g. Slurm, Ray).** Rejected: heavy for one laptop; about 60 lines of bash
  plus idempotent runs cover the need.
- **Seed-exact resume** (saving every RNG state). Rejected: much more code for a property the
  analysis does not need. Resumes are logged instead.

## Consequences

- The pre-fix pilot (`runs/pilot-6e2df51-shared-map-bug`) is kept for reference only.
- See the step budget below for measured costs; the earlier estimate of about 3 h was optimistic.

## Step budget

From the pilot (`runs/pilot`, commit `61489cb`, one seed each, 300k decisions). Each run was
interrupted by two machine restarts and resumed from checkpoints.

| Decisions | TD3 reward / train crash rate | SAC reward / train crash rate |
|---|---|---|
| 100k | 673 / 16% | 612 / 6% |
| 200k | 892 / 6% | 893 / 6% |
| 250k | 923 / 4% | 891 / 7% |
| 300k | 918 / 7% | 868 / 13% |

Episode reward has a maximum of about 1000: 50 s at roughly +1 per decision when flat out.

- SAC plateaus at about 200-225k decisions and drifts slightly down afterwards. Its validation
  completion is 100% from 75k on, with laps of 58.5-58.8 s from 200k.
- TD3 plateaus at about 250-275k. Its validation completion swings between 50% and 100% between
  checkpoints, even while training reward is flat: generalisation to unseen tracks varies from
  checkpoint to checkpoint. This is why validation now uses 6 laps instead of 4.
- Best validation (4 laps): TD3 100% at 57.7 s; SAC 100% at 58.5 s. For comparison, the tuned
  Follow-the-Gap reaches 59.5 s and Pure Pursuit 66.4 s on the same tracks.

**Decision: 300k decisions per run.** Both curves have levelled off. Best-checkpoint selection on
validation protects against late drift.

**Measured cost** with two runs sharing the laptop, including validation and checkpoints:

| | Throughput | Per 300k-step run |
|---|---|---|
| TD3 | 101 steps/s | about 50 min |
| SAC | 70 steps/s | about 71 min |

For 2 algorithms x 5 seeds that is about 11 slot-hours: about 5.5 h at two runs in parallel,
probably about 4 h at three (the processes are limited by Python overhead, not the GPU).
