"""Wrap a trained SB3 model as a :class:`~f1tenth_rl.controllers.Controller`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np

from f1tenth_rl.controllers.base import Action, Obs


class _Predictor(Protocol):
    """The part of an SB3 model we use (TD3 and SAC both provide it)."""

    def predict(
        self,
        observation: Obs,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]: ...


class SB3Controller:
    """Deterministic policy of a trained agent. Sees only ``obs``, never the pose in ``info``."""

    def __init__(self, model: _Predictor, name: str) -> None:
        self._model = model
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def reset(self, track: str) -> None:
        """Policies are memoryless (the action history is in the observation)."""

    def act(self, obs: Obs, info: Mapping[str, Any]) -> Action:
        action, _ = self._model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)
