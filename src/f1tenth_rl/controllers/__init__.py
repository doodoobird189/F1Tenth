"""Controllers: the shared interface and the classical baselines."""

from f1tenth_rl.controllers.base import Controller
from f1tenth_rl.controllers.follow_the_gap import FollowTheGap, FollowTheGapParams
from f1tenth_rl.controllers.pure_pursuit import PurePursuit, PurePursuitParams

__all__ = [
    "Controller",
    "FollowTheGap",
    "FollowTheGapParams",
    "PurePursuit",
    "PurePursuitParams",
]
