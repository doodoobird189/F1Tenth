# 0002. Use Stable-Baselines3 for TD3 and SAC

- **Status:** accepted
- **Date:** 2026-12-16

## Context

The research question is "how do TD3 and SAC compare with classical controllers on unseen tracks", not "can we implement TD3 and SAC". The v1 implementations had silent deviations from the published algorithms:

- SAC added extra noise to the sampled next action, so the entropy term no longer matched the action it was applied to.
- Hyperparameters were hard-coded inside the algorithm, which made the config misleading.
- Twin critics shared one encoder.

Bugs like these produce plausible-looking curves and are hard to detect without a reference.

## Decision

Use Stable-Baselines3 (SB3) TD3 and SAC, pinned to a specific version. Our own code supplies only:

- the environment wrapper
- a feature extractor if needed (an MLP by default, see 0004)
- configuration

Both algorithms get the same environment, reward, network size, step budget and evaluation.

## Alternatives considered

- **Keep custom implementations.** Rejected: worth it only when learning RL internals is the goal, and then they would need testing against SB3 anyway.
- **CleanRL single-file scripts.** Rejected: easy to read, but you copy-paste them rather than import them. That brings back the duplication we are removing.

## Consequences

- New dependencies: `stable-baselines3` (MIT), which pulls in `torch` and `gymnasium`. It earns its place by replacing ~1,500 lines of untested algorithm code with a widely used reference.
- We must follow SB3's API: actions in [-1, 1], and `terminated`/`truncated` handled by the env wrapper.
- SB3 adds some Python overhead per step, roughly 10–30% versus raw PyTorch. The compute budget in 0004 allows for it.
