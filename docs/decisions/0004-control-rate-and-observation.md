# 0004. Control at 20 Hz with action repeat, and observe only onboard signals

- **Status:** accepted (the step budget will be confirmed by the pilot run)
- **Date:** 2026-12-16

## Context

The compute budget is tight: a laptop with an i7-10750H, a GTX 1650 Ti Max-Q (4 GB) and 30 GB of RAM. Benchmarks on this machine (2026-12-16):

| Measurement | Rate |
|---|---|
| Simulator, dt 0.01, 1080-beam LiDAR | 3,900 sim steps/s |
| v1 network (1-D conv, 720 beams), batch 256, GPU | 67 updates/s |
| v1 network, batch 256, CPU | 9 updates/s |
| MLP 256x256 on 108 beams, batch 256, GPU | 300 updates/s |
| MLP 256x256 on 108 beams, batch 256, CPU | 166 updates/s |

The v1 setup (100 Hz control, one update per sim step, 2.5M steps) costs about 11 h per SAC run, or about 72 h for 10 runs.

v1 also fed the policy its heading relative to the track centreline, which a car without a map and localisation cannot measure.

## Decision

- **Action repeat of 5.** The simulator stays at dt = 0.01 s; the policy acts at 20 Hz. That gives 5x fewer decisions and gradient updates, and a shorter effective horizon.
- **Observation:**
  - LiDAR downsampled to about 108 beams, clipped and scaled to [0, 1]
  - measured longitudinal speed and yaw rate
  - the previous 2 actions

  This is everything a real car measures onboard, and nothing from the map.
- **Track geometry is used only in the reward and the termination logic**, never in the policy input.
- **Network:** an MLP (2 x 256) for actor and critics. A 1-D conv extractor stays an optional later ablation.
- **Actions:** the policy outputs [-1, 1]; the env wrapper rescales them to steering and speed limits.
- **Budget:** about 500k decisions per run, giving about 1 h per run and about 10 h for 2 algorithms x 5 seeds. This is an estimate from the F1TENTH literature; the pilot learning curve decides it.

## Alternatives considered

- **Keep 100 Hz control.** Rejected: it costs 5x the compute, and real LiDARs scan at about 40 Hz anyway.
- **Keep the 720-beam 1-D conv.** Rejected: about 2x slower on GPU and unusable on CPU, with no evidence it beats an MLP here.
- **Keep centreline heading in the observation.** Rejected: it is privileged information, which makes the comparison with Follow-the-Gap unfair and blocks deployment later. If needed, it can go to the critic only (asymmetric actor-critic).

## Consequences

- RAM needed per run is about 2 GB, so a GPU run and a CPU run can go side by side.
- If 500k decisions is not enough, 1M takes about 2 h per run, about 20 h in total, which is still feasible.
- The ROS2 node later must run the policy at 20 Hz on the same observation function.
