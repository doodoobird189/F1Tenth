# 0001. Rewrite as one package, simulation only, and archive v1

- **Status:** accepted
- **Date:** 2026-12-16

## Context

A review of the v1 code (final-year project) found problems that invalidate its headline results:

- The evaluation compared two SAC checkpoints, one labelled "TD3".
- Every result was a single deterministic lap from one training seed.
- Agents were tested on their training tracks.
- The reward paid distance moved in any direction.
- Time limits were treated as terminal states.

The code itself had two ~1,700-line training scripts that were ~95% duplicated, settings edited by hand in Python files, and ROS2 nodes that cannot run.

Hardware deployment is out of scope. A ROS2 simulation may follow later.

## Decision

- Tag the v1 state as `v1-thesis` and add a warning to the README now.
- Rewrite as a single installable Python package (`src/` layout).
- Target the F1TENTH gym simulation only.
- Design the observation builder as a pure function, so a later ROS2 node can import it instead of copying it.
- Delete the v1 tree from `main` once v2 can reproduce a baseline lap. Git history and the tag keep it.

## Alternatives considered

- **Incrementally fix v1 in place.** Rejected: the duplication, the global mutable config and the mismatch between training and evaluation are structural. Fixing them one by one would touch almost every line anyway, with no tests to catch regressions.
- **Keep ROS2 in scope now.** Rejected: it doubles the surface area before the simulation results are trustworthy.

## Consequences

- Old results stay visible but are clearly marked as unreliable.
- ROS2 work later only needs a thin node around the shared observation and policy code.
