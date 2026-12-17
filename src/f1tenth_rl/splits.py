"""The fixed train / validation / test track split (docs/decisions/0003 and 0006).

- **train:** tracks the RL agents learn on.
- **validation:** checkpoint selection and baseline tuning.
- **test:** touched once, for the final evaluation.

Reading the test tracks requires ``allow_test=True``, so accidentally tuning or selecting on
them is an error rather than a matter of discipline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SplitName = Literal["train", "validation", "test"]


class TestSetAccessError(RuntimeError):
    """Raised when test tracks are requested without ``allow_test=True``."""

    __test__ = False  # not a pytest test class, despite the name


@dataclass(frozen=True)
class TrackSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def __post_init__(self) -> None:
        groups = (self.train, self.validation, self.test)
        names = [n for g in groups for n in g]
        if len(names) != len(set(names)):
            raise ValueError("A track appears in more than one split (or twice in one)")
        if not all(groups):
            raise ValueError("Every split needs at least one track")

    def tracks(self, split: SplitName, *, allow_test: bool = False) -> tuple[str, ...]:
        """Track names in ``split``. Asking for ``"test"`` requires ``allow_test=True``."""
        if split == "test":
            if not allow_test:
                raise TestSetAccessError(
                    "Test tracks are for the final evaluation only; pass allow_test=True there."
                )
            return self.test
        return self.train if split == "train" else self.validation

    @property
    def all_tracks(self) -> frozenset[str]:
        return frozenset(self.train + self.validation + self.test)


TRACK_SPLIT = TrackSplit(
    # Test: v1's three reported tracks (direct comparison) + YasMarina (tightest corners).
    test=("BrandsHatch", "Nuerburgring", "Spielberg", "YasMarina"),
    # Validation: one medium (Sepang) and one hard (Austin) track by turning per metre.
    validation=("Austin", "Sepang"),
    train=(
        "Budapest",
        "Catalunya",
        "Hockenheim",
        "IMS",
        "Melbourne",
        "MexicoCity",
        "Monza",
        "MoscowRaceway",
        "Oschersleben",
        "Sakhir",
        "SaoPaulo",
        "Silverstone",
        "Sochi",
        "Spa",
        "Zandvoort",
    ),
)
