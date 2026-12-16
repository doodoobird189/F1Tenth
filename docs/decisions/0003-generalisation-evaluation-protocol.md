# 0003. Evaluate generalisation to held-out tracks across seeds

- **Status:** accepted; amended by 0006 (concrete split, 4 test tracks) and 0009 (headline
  aggregate is the mean of per-track means, not pooled IQM)
- **Date:** 2026-12-16

## Context

In v1, all results came from one deterministic lap per controller, on tracks the agents were trained on, from one training seed. Checkpoints were selected on those same tracks, which is the RL version of tuning on the test set. The reported significance tests returned a hard-coded `p = 0.0001` when the variance was zero.

## Decision

1. **Track split:**
   - a training pool of several tracks
   - 2 validation tracks, used for checkpoint selection and baseline tuning
   - 3 test tracks, never touched until the final evaluation

   Tracks are assigned to each split once, by a fixed rule written into the config.
2. **Seeds:** 5 training seeds per algorithm.
3. **Evaluation episodes:** for each (seed, test track), N episodes from randomised start poses along the track with small pose noise. N will be fixed in the config.
4. **Metrics come from simulator state**, not commanded actions:
   - lap time
   - completion rate
   - collisions
   - measured speed
   - lateral deviation
   - steering smoothness
5. **Statistics:** interquartile mean (IQM) with stratified bootstrap confidence intervals over runs (Agarwal et al., 2021, "Deep RL at the Edge of the Statistical Precipice"). No t-tests on deterministic repeats.
6. **Fair baselines:**
   - Follow-the-Gap uses only LiDAR, like the RL agents. It is the like-for-like comparison.
   - Pure Pursuit tracks the race line with its speed profile. It is reported as the reference for what a map-based controller can do, not as an equal competitor.
   - Both baselines are tuned on the validation tracks with a fixed tuning budget.

## Alternatives considered

- **Per-track specialists** (train and test on the same track, with random starts). Rejected: it costs about 40% less compute but cannot support any claim beyond "it can learn this track".
- **Welch t-tests per track.** Rejected: too few runs to check its assumptions, and it ignores variance between seeds.

## Consequences

- More compute: about 500k decisions per run, around 1 h on the current laptop (see 0004).
- If RL agents do not generalise, the result is still honest and reportable.
- The README results table will be generated from result files, never typed by hand.
