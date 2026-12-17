"""The interface every controller implements, RL policies and classical baselines alike.

The evaluation runner only knows this protocol (the Strategy pattern), so all controllers are
measured by exactly the same code under exactly the same rules.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Obs = NDArray[np.float32]
Action = NDArray[np.float32]


class Controller(Protocol):
    """Maps observations to normalised actions in [-1, 1]."""

    @property
    def name(self) -> str:
        """Short label used in results, e.g. ``"pure_pursuit"``."""
        ...

    def reset(self, track: str) -> None:
        """Called at the start of every episode with the track name.

        Map-based controllers load their map here; sensor-only controllers clear their state.
        """
        ...

    def act(self, obs: Obs, info: Mapping[str, Any]) -> Action:
        """Choose an action. ``info`` is the env's latest info (pose, speed, ...).

        Sensor-only controllers must use ``obs`` alone; only declared map-based references (Pure
        Pursuit) may read the pose from ``info``.
        """
        ...
