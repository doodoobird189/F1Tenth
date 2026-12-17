# 0006. Track split, baseline design and evaluation runner

- **Status:** accepted
- **Date:** 2026-12-16

## Context

0003 asked for fixed train/validation/test tracks and fairly tuned baselines. Measuring the 21
tracks by total turning per metre showed that v1's three reported tracks (Spielberg, BrandsHatch,
Nürburgring) all fall in the easier half. Building the baselines then surfaced three facts about
the simulator and the track data:

1. **The published race lines leave about 0.1 m between the car's body and the walls** on every
   track (and run through the wall on YasMarina). Pure Pursuit following them crashed in 8 of 9
   laps.
2. **Blending the race line towards the centre line re-introduces curvature** the race line had
   smoothed out (chicanes), so the file's speed profile no longer fits the line being followed.
3. **The simulator's speed controller brakes very hard:** 19 m/s² per m/s of shortfall, capped at
   9.5 m/s². A small drop in target speed mid-corner exceeds tyre grip and spins the car. This
   applies to every controller, RL included.

## Decision

**Split** (in `src/f1tenth_rl/splits.py`):

| Split | Tracks |
|---|---|
| Test (4) | BrandsHatch, Nuerburgring, Spielberg (direct comparison with v1), YasMarina (tightest corners) |
| Validation (2) | Sepang (medium), Austin (hard) |
| Train (15) | all others, including the IMS oval |

This amends 0003's "3 test tracks" to 4; evaluation is cheap, and it adds hard geometry to the
test set. Reading the test split requires `allow_test=True`, so peeking is an error, not a matter
of discipline. Development and tests use training tracks only.

**Controller interface:** a `Controller` protocol with `reset(track)` and `act(obs, info)`. This
is the Strategy pattern: one evaluation runner measures every controller identically.

**Follow-the-Gap** sees exactly the RL observation (108 min-pooled LiDAR blocks, 10 m range) and
nothing else, which makes it the like-for-like comparison.

**Pure Pursuit** is the map-based reference. It uses:

- the true pose
- the race line, blended towards the centre line by a tunable `raceline_blend` (0 = centre line,
  1 = race line) for a safety margin
- target speeds recomputed from the curvature of the line it actually follows: a cornering limit
  `v = sqrt(a_lat / |κ|)`, then a backward braking pass
- speed preview: the target is the lowest profile speed over the lookahead distance, so braking
  starts early and gently

**Evaluation runner:**

- every controller starts from the same poses with the same noise seeds (common random numbers,
  i.e. paired comparisons)
- start positions are stratified around each lap
- metrics come from simulator state
- outcome is completed, crashed or timeout

## Alternatives considered

- **Use the race line as published.** Rejected: no tracking margin, so the baseline would be a
  strawman.
- **Re-optimise race lines with a wall margin** (e.g. the TUM optimiser). Rejected for now: a heavy
  dependency for a baseline. Blending plus a curvature profile achieves the same goal with about
  40 lines.
- **Give Follow-the-Gap the full 1080-beam scan.** Rejected: it would see more than the RL agents,
  so the comparison would no longer be like-for-like.
- **Stratified split without v1's tracks.** Rejected by choice: keeping them allows a direct
  check of v1's claims on now-held-out tracks.

## Consequences

- Pure Pursuit's defaults are deliberately safe (centre line, 4 m/s² limits). It completed 9/9
  laps on three training tracks before tuning; the tuned values come from the validation tracks.
- The RL agent faces the same aggressive speed controller, so smooth speed changes are part of
  the task. This is worth noting when interpreting RL behaviour.
