"""Predeclared sampling protocol. All lengths in metres and times in seconds."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

ENV = "FetchPickAndPlace-v4"
VERSION = 1
PIXELS = 64
HISTORY = 20
STEPS_PROBE = 31
ACTIONS = ("carry", "retry", "x+", "x-", "y+", "y-")
OFFSETS = ((0.0, 0.0), (0.0, 0.0), (0.051, 0.0), (-0.051, 0.0), (0.0, 0.080), (0.0, -0.080))
GROUPS = ("nominal", "open", "offset-x", "offset-y", "shallow", "diagonal")
SPLITS = {
    "train": 10_000,
    "val": 110_000,
    "test": 210_000,
    "shift": 310_000,
    "audit": 410_000,
    "audit_shift": 510_000,
}
JIG_BASE = 610_000
COUNTS = dict(train=2400, val=360, test=600, shift=600, audit=600, audit_shift=600)
Split = Literal["train", "val", "test", "shift", "audit", "audit_shift"]
RADIUS = 0.024
MAX_STILL = 0.002
HOLD = 5
RELEASE_GAP = 0.074
CONTACT_GAP = 0.026
OBS_CHANNELS = ("left_mm", "right_mm", "dx_mm", "dy_mm", "z_mm", "cmd")


@dataclass(frozen=True)
class Case:
    seed: int
    split: str
    group: str
    bias: tuple[float, float]
    hover: float
    friction: float
    yaw: float
    pitch: float
    tint: tuple[float, float, float]
    luminance: float

    @property
    def open_loop_fault(self) -> bool:
        return self.group == "open"


def make_case(split: str, index: int) -> Case:
    """Generate stratified stress tests. Case metadata never enters a policy."""
    if (split not in SPLITS and split != "jig") or not 0 <= index < 100_000:
        raise ValueError(f"Invalid case: {split}:{index}")
    seed = (JIG_BASE if split == "jig" else SPLITS[split]) + index
    rng = np.random.default_rng([seed, 451])
    group = GROUPS[index % len(GROUPS)]
    hard = split in ("shift", "audit_shift", "jig")
    dx, dy = rng.uniform(-0.007, 0.007, 2)
    h = rng.uniform(-0.002, 0.005)
    sign = rng.choice([-1, 1])
    if group in ("offset-x", "diagonal"):
        dx = sign * (rng.uniform(0.059, 0.074) if hard else rng.uniform(0.034, 0.063))
    if group == "offset-y":
        dy = sign * (rng.uniform(0.082, 0.104) if hard else rng.uniform(0.055, 0.088))
    if group == "diagonal":
        dy = rng.choice([-1, 1]) * rng.uniform(0.016, 0.038 if hard else 0.030)
    if group == "shallow":
        h = rng.uniform(0.047, 0.068) if hard else rng.uniform(0.029, 0.060)
    if hard:
        # Simultaneous camera, appearance and physical shifts, not a real-robot test.
        friction = rng.uniform(0.38, 0.65)
        yaw = rng.choice([-1, 1]) * rng.uniform(9, 16)
        pitch = rng.choice([-1, 1]) * rng.uniform(6, 10)
        tint = (0.97, rng.uniform(0.42, 0.62), 0.10)
    else:
        friction = rng.uniform(0.72, 1.22)
        yaw = rng.uniform(-5, 5)
        pitch = rng.uniform(-3, 3)
        tint = (0.94, rng.uniform(0.16, 0.37), 0.055)
    return Case(
        seed,
        split,
        group,
        (float(dx), float(dy)),
        float(h),
        float(friction),
        float(yaw),
        float(pitch),
        tuple(map(float, tint)),
        float(rng.uniform(0.72, 1.10)),
    )
