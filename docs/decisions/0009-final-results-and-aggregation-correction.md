# 0009. Correct the aggregate statistic after the final evaluation; findings

- **Status:** accepted
- **Date:** 2026-12-17

## Context

The final evaluation (`results/final/main`) ran once, at revision `408e05b`. It covered:

- 10 RL runs (TD3 and SAC, 5 seeds each, best validation checkpoint) and both tuned baselines
- 4 held-out test tracks, 10 identical start poses each

Its first report aggregated runs with **pooled IQM**, as decided in 0003. That headline showed
98% completion for TD3 and SAC, yet the same report's per-track table showed TD3 completing 12%
and SAC 28% of laps on YasMarina.

The cause is the statistic. IQM discards the worst 25% of runs. With 4 tracks x 5 seeds pooled,
the 5 YasMarina runs are exactly that quarter, so the hardest track vanished from the headline.
IQM was designed for robustness to outlier *seeds*. Pooling across tracks of very different
difficulty turns that into ignoring the hard track.

## Decision

- **Headline aggregate:** the mean over tracks (each track weighted equally) of the per-track mean
  over runs, with the same stratified bootstrap CIs. This is now the default in
  `evaluation.stats`. A regression test reproduces the trimming.
- **Worst-track completion column** in the report, so a failing track is visible even in
  aggregate.
- **Probability of improvement is unchanged:** it was already averaged per track.
- **The report is rebuilt from the saved episodes** (`f1tenth-rl report main`). There was no new
  simulation, no re-selection of checkpoints, and no change to the experiment. The first report
  is kept as `docs/results/main/report-pooled-iqm.md`.

**This is a change of analysis made after seeing the test results.** It is disclosed here because
it is one. It corrects a statistic that misrepresented the data; it is not a search for a
favourable one. The corrected headline is *less* favourable to the RL agents.

## Findings

- **On the three test tracks within the training range** (BrandsHatch, Nürburgring, Spielberg),
  both RL algorithms complete 94-100% of laps. TD3 has the fastest mean lap on all three, by
  0.3-1.7% over the tuned Follow-the-Gap; SAC is within 1.1% of Follow-the-Gap either way. Both
  are 6-11% faster than Pure Pursuit. Lap times average completed laps only, which slightly
  favours a controller that crashes on a hard start.
- **On YasMarina, the RL policies fail:** TD3 12%, SAC 28% completion. Both baselines complete
  100%.
  - Crashes cluster at the same three corners for nearly every seed of both algorithms. These are
    YasMarina's tightest corners: centreline radius about 0.92, 0.79 and 0.75 m, against 0.79 m
    for the tightest corner in all 15 training tracks (approximate, from the 0.4 m polyline).
  - One SAC seed completes 9/10 laps; one TD3 seed 4/10.
- **Validation could not have revealed this.** The validation tracks' tightest corners are gentler
  (Austin 0.90 m, Sepang 1.17 m), and every selected checkpoint completed 6/6 validation laps.
- **Overall** (corrected aggregate), the tuned, sensor-only Follow-the-Gap is the most reliable
  and has the highest effective lap speed. The RL agents match or slightly beat its lap times
  where they generalise, and fail where the geometry is beyond their training distribution.

## Limitations

- Only 4 test tracks, and only one of them is hard. Conclusions about "hard geometry" rest on a
  single track.
- Ten start poses per track; deterministic simulator apart from LiDAR noise.
- Simulation only; one vehicle model; one aggressive speed controller (0006).
- Checkpoint selection used validation tracks without corners as tight as YasMarina's. A
  validation set covering the training set's hardest geometry is the obvious next step.

## Consequences

- 0003 is amended: the headline statistic is the mean of per-track means, not pooled IQM.
- The README Results section is generated from the corrected report (`f1tenth-rl publish main`).
