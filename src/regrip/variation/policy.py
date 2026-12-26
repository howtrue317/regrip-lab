"""Use the released policy with a single unpaired simulated camera observation."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .controller import action
from .factorial import CANDIDATES, METHODS, fingerprints


@dataclass(frozen=True)
class Decision:
    correction_m: np.ndarray | None
    visible: np.ndarray
    reason: str


class RecoveryPolicy:
    """Load once, decide from RGB, mount calibration in degrees and hand history in mm."""

    def __init__(self, root=Path("."), method=None):
        from ..residual import load_residual
        from . import masks, semantic

        root = Path(root)
        weights = root / "examples/factor"
        original = root / "examples/variation/mount"
        residual = root / "examples/weights/residual.npz"
        lock = json.loads((root / "results/factor/frozen.json").read_text(encoding="utf8"))
        if lock["selected"] not in CANDIDATES or lock["weights"] != fingerprints(
            weights, original, residual
        ):
            raise ValueError("Release weights differ from the locked comparison")
        self.name = lock["selected"] if method is None else method
        self.variant = METHODS[self.name]
        if lock["methods"][self.name] != self.variant.describe():
            raise ValueError("Unexpected method specification")
        self.net = load_residual(residual)
        if self.variant.vision in semantic.HEADS:
            self.sensor = semantic.read(weights, self.variant.vision)
        elif self.variant.vision in ("table", "cnn"):
            self.sensor, self.table = masks.read(original)

    def segment(self, rgb):
        from ..geometry import red_mask
        from . import masks, semantic

        mode = self.variant.vision
        if mode == "red":
            return red_mask(rgb)
        if mode == "table":
            return self.table[masks.cube(rgb)] > 0.5
        fn = masks.probabilities if mode == "cnn" else semantic.probabilities
        return fn(self.sensor, rgb[None])[0] >= 0.5

    def decide(self, rgb, yaw, pitch, trace):
        rgb = np.asarray(rgb)
        trace = np.asarray(trace, dtype=np.float32)
        if rgb.shape != (64, 64, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected one 64 x 64 uint8 RGB input")
        if trace.shape != (20, 6) or not np.isfinite(trace).all():
            raise ValueError("Expected one finite 20 x 6 trace")
        if not (-25 <= yaw <= 25 and -20 <= pitch <= 20):
            raise ValueError("Check degree units and camera bounds")
        mask = self.segment(np.ascontiguousarray(rgb))
        offset = action(self.net, mask, yaw, pitch, trace, self.variant)
        if offset is None:
            reason = "carry"
        elif mask.sum() >= 7:
            reason = "project"
        elif not np.any(offset):
            reason = "retry_in_place"
        else:
            reason = "occluded"
        return Decision(offset, mask, reason)
