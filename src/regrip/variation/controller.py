"""RGB, mount angles and the pre-decision 20 x 6 trace are the entire policy API."""

from dataclasses import dataclass

import numpy as np

from ..baselines import is_holding
from ..geometry import clamp, project_mask, red_mask
from ..protocol import RELEASE_GAP


@dataclass(frozen=True)
class Variant:
    vision: str
    gate: str


PILOT = {
    "legacy": Variant("red", "legacy"),
    "gate": Variant("red", "settled"),
    "table": Variant("table", "settled"),
    "mask": Variant("cnn", "legacy"),
    "instant": Variant("cnn", "relaxed"),
    "joint": Variant("cnn", "settled"),
}

DEVELOPMENT = {
    "legacy": Variant("red", "legacy"),
    "gate": Variant("red", "relaxed"),
    "table": Variant("table", "relaxed"),
    "cnn": Variant("cnn", "relaxed"),
    "sharp": Variant("sharp", "relaxed"),
    "strict": Variant("strict", "relaxed"),
    "hybrid": Variant("hybrid", "relaxed"),
    "hybrid80": Variant("hybrid80", "relaxed"),
    "hybrid90": Variant("hybrid90", "relaxed"),
}


def hold(trace, gate):
    if gate == "legacy":
        return bool(is_holding(trace[None])[0])
    gap = trace[-5:, :2].sum(1)
    plausible = 8.0 <= gap[-1] < 1000 * RELEASE_GAP
    if gate == "relaxed":
        return bool(plausible)
    if gate == "settled":
        return bool(plausible and (trace[-5:, 5] < 0).all() and np.ptp(gap) < 2.0)
    raise ValueError("Unknown gate")


def segment(rgb, prob, colors, vision):
    if vision == "red":
        return red_mask(rgb)
    if vision == "table":
        return colors > 0.5
    if vision == "cnn":
        return prob >= 0.5
    if vision == "sharp":
        return prob >= 0.8
    if vision == "strict":
        return prob >= 0.9
    thresholds = {"hybrid": 0.5, "hybrid80": 0.8, "hybrid90": 0.9}
    if vision in thresholds:
        warm = red_mask(rgb)
        return warm if warm.sum() >= 7 else prob >= thresholds[vision]
    raise ValueError("Unknown vision method")


def action(net, mask, yaw, pitch, trace, gate):
    """Never request a second retry or change a motion primitive."""
    from ..residual import correct

    if hold(trace, gate):
        return None
    raw, obs = project_mask(mask, yaw, pitch, trace)
    return clamp(raw, correct(net, obs) if obs[4] > 0 else None)


def infer(weights, residual, rgb):
    from ..learning import configure
    from ..residual import load_residual
    from .masks import cube, probabilities, read

    configure(0)
    model, lut = read(weights)
    return load_residual(residual), probabilities(model, rgb), lut[cube(rgb)]
