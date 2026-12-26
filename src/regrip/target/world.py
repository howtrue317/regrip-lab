"""Three dynamic objects on the Fetch table. Policy code never imports this module."""

import colorsys
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from ..protocol import HOLD, MAX_STILL, RADIUS, RELEASE_GAP, Case
from ..sim import Cell
from .router import VIEWS as VIEWS

PARTITIONS = {
    "smoke": (8_000_000, 24),
    "train": (8_010_000, 2400),
    "dev": (8_020_000, 320),
    "test": (8_030_000, 1200),
}
OBJECTS = ("object0", "object1", "object2")
SHIFT_LIMIT = 0.020


@dataclass(frozen=True)
class Layout:
    case: Case
    colors: np.ndarray
    xy: np.ndarray
    center: np.ndarray
    goal: np.ndarray
    screen: float | None
    near: bool

    @property
    def stratum(self):
        return ("near" if self.near else "apart") + (
            "_screen" if self.screen is not None else "_clear"
        )


def layout(split, i):
    start, n = PARTITIONS[split]
    if not 0 <= i < n:
        raise ValueError("Layout outside split")
    seed = start + i
    rng = np.random.default_rng([seed, 875])
    near = i % 4 >= 2
    perturb = split not in ("train",)
    center = np.array([1.31, 0.695]) + rng.uniform(-0.032, 0.032, 2)
    goal = center + [rng.choice([-1, 1]) * rng.uniform(0.04, 0.092), rng.uniform(0.194, 0.238)]
    # Three positions around a single common proposal. No coordinate encodes the query.
    angle = rng.uniform(0, 2 * np.pi) + np.arange(3) * (2 * np.pi / 3) + rng.uniform(-0.09, 0.09, 3)
    radii = rng.uniform(0.066, 0.086, (3, 1))
    xy = center + radii * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    xy = xy[rng.permutation(3)]
    base = rng.random()
    close = rng.uniform(0.024, 0.050) if perturb else rng.uniform(0.025, 0.065)
    hues = base + np.array([0, close if near else rng.uniform(0.22, 0.37), rng.uniform(0.49, 0.70)])
    colors = np.array(
        [
            colorsys.hsv_to_rgb(h % 1, rng.uniform(0.58, 0.98), rng.uniform(0.63, 1.0))
            for h in rng.permutation(hues)
        ]
    )
    colors = np.rint(colors * 255).astype(np.uint8)
    screen = float(rng.uniform(-0.070, 0.070)) if i % 2 else None
    lim = 18 if perturb else 14
    case = Case(
        seed,
        split,
        "open",
        (0.0, 0.0),
        float(rng.uniform(0.052, 0.065)),
        float(rng.uniform(0.45, 1.05)),
        float(rng.uniform(-lim, lim)),
        float(rng.uniform(5, lim)),
        tuple(colors[0] / 255),
        float(rng.uniform(0.67, 1.18)),
    )
    return Layout(case, colors, xy, center, goal, screen, near)


@dataclass(frozen=True)
class Score:
    clean: bool
    placed: bool
    wrong: bool
    disturbed: bool
    lifted: bool
    miss: float
    shift: float
    reason: str


def score(positions, jaw, target, goal, height):
    """The first position is the fork. Each later row is sampled once per control step."""
    if target not in range(3) or not np.isfinite(positions).all() or not np.isfinite(jaw).all():
        raise ValueError("Invalid trajectory")
    if positions.shape != (len(jaw) + 1, 3, 3) or len(jaw) < HOLD:
        raise ValueError("Expected full trajectories")
    other = np.arange(3) != target
    shift = float(np.linalg.norm(positions[:, other, :2] - positions[0, other, :2], axis=-1).max())
    disturbed = shift > SHIFT_LIMIT
    up = positions[1:, :, 2].max(0) > height + 0.05
    wrong, lifted = bool(up[other].any()), bool(up[target])
    end = positions[-HOLD:, target]
    d = np.linalg.norm(end - goal, axis=1)
    stable = bool(np.linalg.norm(np.diff(end, axis=0), axis=1).max() < MAX_STILL)
    released = bool(np.min(jaw[-HOLD:]) > RELEASE_GAP)
    placed = lifted and stable and released and bool(np.all(d <= RADIUS))
    clean = placed and not (wrong or disturbed)
    reason = next(
        (
            name
            for event, name in [
                (wrong, "wrong_lift"),
                (disturbed, "disturbed"),
                (not lifted, "no_lift"),
                (not released, "held"),
                (not stable, "unstable"),
                (not placed, "miss"),
            ]
            if event
        ),
        "ok",
    )
    return Score(clean, placed, wrong, disturbed, lifted, float(1000 * d[-1]), 1000 * shift, reason)


class Trio(Cell):
    """Keep the original servo, weld, horizon and mass. Record all three bodies."""

    def __init__(self):
        super().__init__()
        spec = mj.MjSpec.from_file(self.env.fullpath)
        for j, name in enumerate(OBJECTS[1:]):
            b = spec.worldbody.add_body(name=name, pos=[1.2 + 0.18 * j, 0.6, 0.425])
            b.add_freejoint(name=name + ":joint")
            b.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, size=[0.025] * 3, mass=2, condim=3)
        # Optical obstruction outside the pickup cluster. No contact forces from the screen.
        b = spec.worldbody.add_body(name="shield", pos=[1.31, 0.53, 0.49])
        b.add_geom(
            name="screen",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.069, 0.003, 0.086],
            rgba=[0.34, 0.39, 0.46, 1],
            contype=0,
            conaffinity=0,
        )
        m = spec.compile()
        if (m.nq, m.nv) != (self.model.nq + 14, self.model.nv + 12):
            raise ValueError("Unexpected Fetch topology")
        m.eq_data[:] = self.model.eq_data
        for name in OBJECTS[1:]:
            idx = m.joint(name + ":joint").dofadr[0]
            src = m.joint("object0:joint").dofadr[0]
            m.dof_damping[idx : idx + 6] = m.dof_damping[src : src + 6]
        self.env.initial_qpos = np.r_[self.env.initial_qpos, m.qpos0[-14:]]
        self.env.initial_qvel = np.r_[self.env.initial_qvel, np.zeros(12)]
        self.model = self.env.model = self.env.mujoco_renderer.model = m
        self.data = self.env.data = self.env.mujoco_renderer.data = mj.MjData(m)
        self._style()
        self.bodies = np.array([m.body(name).id for name in OBJECTS])
        self.geoms = np.array([m.geom(name).id for name in OBJECTS])
        self.hook = self._instrument
        self.capture = None

    def reset_layout(self, t):
        self.layout = t
        self.track = []
        super().reset(t.case)
        self.pick = np.r_[t.center, self.table]
        self.goal = np.r_[t.goal, self.table]
        self.env.goal = self.goal.copy()
        self.model.site("target0").pos[:] = (
            self.goal - [0, 0, 0.024] - self.data.body("floor0").xpos
        )
        for j, name in enumerate(OBJECTS):
            self.model.geom(name).rgba[:] = np.r_[t.colors[j] / 255, 1.0]
            self.model.geom(name).friction[0] = t.case.friction
            q = self.data.joint(name + ":joint")
            q.qpos[:] = np.r_[t.xy[j], self.table, 1.0, 0.0, 0.0, 0.0]
            q.qvel[:] = 0
        self.model.body("shield").pos[:] = self.pick + [t.screen or 0, -0.161, 0.061]
        self.model.geom("screen").rgba[3] = float(t.screen is not None)
        mj.mj_forward(self.model, self.data)
        self.obs = self.env._get_obs()["observation"].copy()
        self.start = self.obs[3:6].copy()

    def poses(self):
        return self.data.xpos[self.bodies].copy()

    def _instrument(self, cell, phase):
        self.track.append(self.poses())
        if self.capture is not None:
            self.capture(cell, phase)

    def probe(self):
        fork = super().probe()
        self.fork_xyz = self.poses()
        self.fork_steps = fork.steps
        return fork

    def restore(self, cp):
        super().restore(cp)
        del self.track[cp.steps :]

    def score(self):
        xyz = np.stack([self.fork_xyz, *self.track[self.fork_steps :]])
        jaw = np.asarray(self.rows[self.fork_steps :])[:, 6:8].sum(1)
        return tuple(score(xyz, jaw, i, self.goal, self.table) for i in range(3))

    def labels(self, cam, angle):
        cam.renderer.enable_segmentation_rendering()
        try:
            seg = cam.observe(self, azimuth_offset=angle)
        finally:
            cam.renderer.disable_segmentation_rendering()
        masks = (seg[..., 0, None] == self.geoms) & (seg[..., 1, None] == mj.mjtObj.mjOBJ_GEOM)
        return (masks * np.arange(1, 4)).sum(axis=-1).astype(np.uint8)
