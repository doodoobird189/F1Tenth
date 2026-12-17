"""The reward: normalised track progress, a small steering-change penalty, and a crash penalty.

The progress term is the change in a potential (the car's arc-length position along the track),
so its sum over an episode equals net progress. This is potential-based shaping (Ng, Harada &
Russell, 1999): it adds no loop the agent can exploit by circling, reversing or weaving. With
discounting, reaching the same progress sooner is worth more, so maximising return means
minimising lap time. No speed or heading bonus is needed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardTerms:
    """Reward components for one decision, kept separate so each can be logged."""

    progress: float
    steer_rate: float
    crash: float

    @property
    def total(self) -> float:
        return self.progress + self.steer_rate + self.crash


def compute_reward(
    delta_s: float,
    steer_change: float,
    crashed: bool,
    *,
    max_progress_per_decision: float,
    steer_rate_weight: float,
    crash_penalty: float,
) -> RewardTerms:
    """Reward for one decision.

    Args:
        delta_s: Signed progress along the centre line during this decision, metres.
        steer_change: Change in normalised steering action since the previous decision.
        crashed: Whether the car collided during this decision.
        max_progress_per_decision: ``speed_max * decision_dt``. Progress is divided by it, so
            driving flat out along the centre line earns about +1 per decision.
        steer_rate_weight: Weight on ``steer_change ** 2``.
        crash_penalty: Subtracted once, on the decision where the crash happens.
    """
    if max_progress_per_decision <= 0:
        raise ValueError("max_progress_per_decision must be positive")
    return RewardTerms(
        progress=delta_s / max_progress_per_decision,
        steer_rate=-steer_rate_weight * steer_change**2,
        crash=-crash_penalty if crashed else 0.0,
    )


def episode_end(
    *, crashed: bool, steps: int, laps: int, max_steps: int, max_laps: int | None
) -> tuple[bool, bool]:
    """Decide ``(terminated, truncated)`` for the Gymnasium API.

    Only a crash *terminates*: it is the one true end of the task, after which no more reward
    can come. A time limit or a reached lap target *truncates*: the episode is cut for practical
    reasons, and the learner must keep estimating the value that would have followed. Treating
    those as terminal (as v1 did) teaches the agent that the world ends at the time limit.
    """
    terminated = crashed
    lap_target_met = max_laps is not None and laps >= max_laps
    truncated = not terminated and (steps >= max_steps or lap_target_met)
    return terminated, truncated
