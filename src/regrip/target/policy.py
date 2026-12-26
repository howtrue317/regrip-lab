"""Streaming multi-object policy. Inputs contain no simulator identifiers or ground truth."""

import json
from pathlib import Path

import numpy as np

from ..data import digest
from ..geometry import clamp
from .calibration import predict
from .calibration import read as read_calibration
from .features import describe
from .perception import ROTATIONS
from .router import VIEWS, Cue, decide
from .segment import infer
from .segment import read as read_grounder


class TargetPolicy:
    """The caller supplies the 64² image, RGB material cue, known mount and hand trace.

    get_view accepts an azimuth offset in degrees (not an array index) and is
    called at most once. Use reading.action_mm / 1000 before passing to Cell.execute.
    """

    def __init__(self, root=Path(".")):
        root = Path(root)
        lock = json.loads((root / "results/target/frozen.json").read_text())
        for name in ("grounder", "projection"):
            if lock["weights"][name] != digest(root / f"examples/target/{name}.npz"):
                raise ValueError("Policy weights do not match development selection")
        self.grounder = read_grounder(root)
        self.calibration = read_calibration(root)
        self.rule = lock["selected"]
        self.risk_rule = lock["risk"]

    def inspect(self, rgb, chip, yaw, pitch, trace, angle=0):
        trace = np.asarray(trace, dtype=np.float32)
        if (
            not -25 <= yaw <= 25
            or not -20 <= pitch <= 20
            or angle not in VIEWS
            or trace.shape != (20, 6)
            or not np.isfinite(trace).all()
        ):
            raise ValueError("Invalid calibration or gripper history")
        if trace[-1, :2].sum() < 74 or not (trace[-5:, 5] > 0).all():
            raise ValueError("This policy is calibrated for a missed, open close")
        p = infer(self.grounder, np.asarray(rgb)[None], np.asarray(chip)[None])[0]
        raw, x, n = describe(p, yaw, pitch, trace)
        fit, risk = predict(self.calibration, raw, x, n, angle)

        def bounded(v):
            return np.round(clamp(v) * 1000, 3)

        cue = Cue(
            VIEWS.index(angle),
            bounded(ROTATIONS[angle] @ raw),
            bounded(fit),
            n,
            round(float(risk), 5),
        )
        return cue, p >= 0.5

    def decide(self, rgb, chip, yaw, pitch, trace, get_view, *, mode="active"):
        params = chip, yaw, pitch, trace
        first = self.inspect(rgb, *params)[0]
        plans = {
            "single": {**self.rule, "gate": "never"},
            "active": self.rule,
            "always": {**self.rule, "gate": "always"},
            "risk": self.risk_rule,
        }
        if mode not in plans:
            raise ValueError("Unknown sensing mode")

        def acquire(k):
            return self.inspect(get_view(VIEWS[k]), *params, angle=VIEWS[k])[0]

        return decide(first, acquire, **plans[mode])
