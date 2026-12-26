"""A lazy camera API. Decisions may see only the acquired views."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

VIEWS = (0, 180, -90, 90)
CENTERS = ("raw", "fit", "guard")
ANGLES = ("back", "right", "left", "near")
THRESHOLDS = {
    "support": (7, 15, 25, 40, 55, 70, 85, 100, 125, 150, 175),
    "risk": (1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60),
}
GUARD = 3.0


@dataclass(frozen=True)
class Cue:
    view: int
    raw: np.ndarray
    fit: np.ndarray
    support: int
    risk: float

    def source(self, mode):
        if mode not in CENTERS:
            raise ValueError("Unknown projection")
        if mode == "guard":
            return "raw" if self.risk > GUARD else "fit"
        return mode

    def position(self, mode):
        return self.raw if self.source(mode) == "raw" else self.fit


@dataclass(frozen=True)
class Reading:
    primary: Cue
    extra: Cue | None
    chosen: Cue
    center: str

    @property
    def action_mm(self):
        return self.chosen.position(self.center)


def request(first, gate, cut):
    if gate == "support":
        return first.support < cut
    if gate == "risk":
        return first.risk > cut
    if gate in ("always", "never"):
        return gate == "always"
    raise ValueError("Unknown trigger")


def alternative(first, angle, center):
    if angle == "near":
        return 3 if first.position(center)[0] >= 0 else 2
    if angle in ANGLES[:3]:
        return ANGLES.index(angle) + 1
    raise ValueError("Invalid camera choice")


def decide(first: Cue, get_view: Callable[[int], Cue], *, center, angle, gate, cut):
    """The camera callback receives a bank index, never privileged scene state."""
    if first.view != 0:
        raise ValueError("Expected primary camera")
    if not request(first, gate, cut):
        return Reading(first, None, first, center)
    idx = alternative(first, angle, center)
    other = get_view(idx)
    if other.view != idx:
        raise ValueError("Camera callback returned the wrong view")
    use = other.risk < first.risk
    return Reading(first, other, other if use else first, center)
