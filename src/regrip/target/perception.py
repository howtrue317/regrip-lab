"""Single-frame estimates in millimetres. No simulator state or object order enters here."""

from dataclasses import dataclass

import numpy as np

from ..geometry import project_mask

ROTATIONS = {
    0: np.eye(2),
    180: -np.eye(2),
    -90: np.array([[0.0, 1.0], [-1.0, 0.0]]),
    90: np.array([[0.0, -1.0], [1.0, 0.0]]),
}


@dataclass(frozen=True)
class Observation:
    center: np.ndarray
    mask: np.ndarray
    support: int
    purity: float
    spread: float
    angle: int


def color_match(rgb, chip):
    """Brightness-invariant RGB threshold with no learned segmentation."""
    x = rgb.astype(float) / 255
    c = chip.astype(float) / 255
    norm = x / x.max(-1, keepdims=True).clip(min=0.03)
    distance = np.abs(norm - c / max(c.max(), 0.03)).max(-1)
    return (distance < 0.115) & (x.max(-1) > 0.12)


def estimate(residual, p, yaw, pitch, trace, angle=0):
    from ..residual import correct

    mask = p >= 0.5
    n = int(mask.sum())
    raw, features = project_mask(mask, yaw, pitch, trace)
    if n < 7:
        center = np.zeros(2)
    else:
        delta = correct(residual, features)
        center = ROTATIONS[angle] @ (raw + np.clip(delta, -18, 18))
    purity = float(p[mask].mean()) if n else 0.0
    spread = float(np.linalg.norm(features[7:9]) * 5)
    return Observation(center, mask, n, purity, spread, angle)


def action(obs):
    from ..geometry import clamp

    return clamp(obs.center)
