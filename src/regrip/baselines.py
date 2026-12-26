"""Non-learning policies. Only camera and proprioceptive signals are consumed."""

import numpy as np

from .protocol import CONTACT_GAP, RELEASE_GAP


def is_holding(trace):
    gap = trace[:, -1, :2].sum(axis=1) * 0.001
    return (gap >= CONTACT_GAP) & (gap < RELEASE_GAP)


def color_servo(rgb, trace):
    """A strong, cheap geometry heuristic calibrated for the nominal camera.

    Estimate cube displacement in the view, then map to the same six skills.
    A fully occluded block is usually behind the gripper (+y in train).
    """
    img = rgb.astype(np.float32)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mask = (r > 85) & (r > g * 1.26) & (r > b * 1.9)
    actions = np.ones(len(img), dtype=np.int64)
    for i, frame in enumerate(mask):
        y, x = np.nonzero(frame)
        if len(x) < 7:
            actions[i] = 4
            continue
        # Pixel center of the unheld block in the nominal 64x64 camera.
        dx, dy = (x.mean() - 31.5) / 10.5, (36 - y.mean()) / 12.0
        if max(abs(dx), abs(dy)) < 0.52:
            continue
        actions[i] = (2 if dx > 0 else 3) if abs(dx) > abs(dy) else (4 if dy > 0 else 5)
    return np.where(is_holding(trace), 0, actions)


def baselines(rgb, trace):
    n = len(rgb)
    return {
        "carry": np.zeros(n, dtype=int),
        "retry": np.ones(n, dtype=int),
        "aperture": np.where(is_holding(trace), 0, 1),
        "color": color_servo(rgb, trace),
    }
