## Final evaluation on held-out tracks: BrandsHatch, Nuerburgring, Spielberg, YasMarina

10 start poses per track, identical for every controller. Effective lap speed = track length / lap time, with a crash or timeout counted as 0. Evaluated at revision `408e05b`; report generated at `ca1a6bd`.

### Aggregate over test tracks

Mean over tracks (each track weighted equally) of the per-track mean over runs; 95%
stratified bootstrap confidence intervals over runs. *Worst track* is the track with the
lowest completion rate.

| Controller | Runs | Effective lap speed (m/s) | Completion rate | Worst track |
|---|---:|---|---|---|
| TD3 | 20 | 6.02 [5.77, 6.32] | 77% [74%, 81%] | 12% (YasMarina) |
| SAC | 20 | 6.25 [5.76, 6.86] | 80% [74%, 88%] | 28% (YasMarina) |
| Follow-the-Gap (tuned) | 4 | 7.66 [7.66, 7.66] | 100% [100%, 100%] | 100% (all tracks) |
| Pure Pursuit (tuned, map-based) | 4 | 7.02 [7.02, 7.02] | 100% [100%, 100%] | 100% (all tracks) |

### Probability of improvement (effective lap speed, row beats column)

| | TD3 | SAC | Follow-the-Gap (tuned) | Pure Pursuit (tuned, map-based) |
|---|---:|---:|---:|---:|
| TD3 | - | 0.63 | 0.50 | 0.65 |
| SAC | 0.37 | - | 0.40 | 0.70 |
| Follow-the-Gap (tuned) | 0.50 | 0.60 | - | 1.00 |
| Pure Pursuit (tuned, map-based) | 0.35 | 0.30 | 0.00 | - |

### Per track: mean lap time over completed laps (s), and completion rate

| Track | TD3 | SAC | Follow-the-Gap (tuned) | Pure Pursuit (tuned, map-based) |
|---|---|---|---|---|
| BrandsHatch | 45.14 (100%) | 45.58 (100%) | 45.40 (100%) | 48.84 (100%) |
| Nuerburgring | 57.05 (100%) | 57.36 (100%) | 58.02 (100%) | 64.19 (100%) |
| Spielberg | 44.18 (96%) | 44.37 (94%) | 44.30 (100%) | 47.32 (100%) |
| YasMarina | 52.33 (12%) | 53.03 (28%) | 54.24 (100%) | 60.65 (100%) |
