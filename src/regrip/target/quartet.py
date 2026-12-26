"""Out-of-distribution transfer cell with four different widths and two viewing barriers."""

import colorsys
from itertools import combinations

import mujoco as mj
import numpy as np

from ..protocol import Case
from ..sim import Cell
from .router import VIEWS
from .world import Layout, Trio, score

WIDTHS = (34, 42, 50, 58)
NAMES = tuple(f"object{i}" for i in range(4))
SETS = {"smoke": (8_069_000, 12), "dev": (8_070_000, 144), "test": (8_080_000, 600)}
SIDES = tuple(combinations(VIEWS, 2))


def problem(split, i):
    start, n = SETS[split]
    if not 0 <= i < n:
        raise ValueError("Invalid transfer index")
    seed = start + i
    rng = np.random.default_rng([seed, 91783])
    near = bool(i % 12 >= 6)
    center = np.array([1.30, 0.69]) + rng.uniform(-0.025, 0.025, 2)
    goal = center + np.array(
        [rng.choice([-1, 1]) * rng.uniform(0.035, 0.086), rng.uniform(0.195, 0.231)]
    )
    a = rng.uniform(0, np.pi * 2) + np.arange(4) * (np.pi / 2) + rng.uniform(-0.065, 0.065, 4)
    xy = center + np.stack([np.cos(a), np.sin(a)], -1) * rng.uniform(0.076, 0.088, (4, 1))
    gap = rng.uniform(0.02, 0.05) if near else rng.uniform(0.18, 0.28)
    hues = rng.random() + np.array([0.0, gap, rng.uniform(0.43, 0.56), rng.uniform(0.68, 0.81)])
    paint = [
        colorsys.hsv_to_rgb(h % 1, rng.uniform(0.58, 0.98), rng.uniform(0.63, 1.0))
        for h in rng.permutation(hues)
    ]
    colors = np.rint(np.array(paint) * 255).astype(np.uint8)
    case = Case(
        seed,
        "four_" + split,
        "open",
        (0, 0),
        float(rng.uniform(0.052, 0.065)),
        float(rng.uniform(0.45, 1.05)),
        float(rng.uniform(-18, 18)),
        float(rng.uniform(5, 18)),
        tuple(colors[0] / 255),
        float(rng.uniform(0.67, 1.18)),
    )
    shifts = rng.uniform(-0.06, 0.06, 2)
    return (
        Layout(case, colors, xy[rng.permutation(4)], center, goal, float(shifts[0]), near),
        SIDES[i % 6],
        shifts,
    )


def grade(track, jaw, j, goal, height):
    """Reduce all neighbors to the extreme horizontal excursion and maximum lift.

    Those are the two sufficient statistics in the existing three-body score.
    They can come from different objects.
    """
    other = np.array([k for k in range(4) if k != j])
    delta = np.linalg.norm(track[:, other, :2] - track[0, other, :2], axis=2)
    far = other[delta.max(0).argmax()]
    high = other[track[:, other, 2].max(0).argmax()]
    return score(track[:, [j, far, high]], jaw, 0, goal, height)


class Quartet(Trio):
    def __init__(self):
        Cell.__init__(self)
        spec = mj.MjSpec.from_file(self.env.fullpath)
        spec.geom("object0").size[1] = WIDTHS[0] / 2000
        for j, name in enumerate(NAMES[1:], 1):
            body = spec.worldbody.add_body(name=name, pos=[1.1 + j * 0.10, 0.6, 0.425])
            body.add_freejoint(name=name + ":joint")
            body.add_geom(
                name=name,
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[0.025, WIDTHS[j] / 2000, 0.025],
                mass=2,
                condim=3,
            )
        for suffix in ("", "2"):
            barrier = spec.worldbody.add_body(name="shield" + suffix, pos=[1.3, 0.51, 0.49])
            barrier.add_geom(
                name="screen" + suffix,
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[0.069, 0.003, 0.086],
                rgba=[0.34, 0.39, 0.46, 1],
                contype=0,
                conaffinity=0,
            )
        m = spec.compile()
        if (m.nq, m.nv) != (self.model.nq + 21, self.model.nv + 18):
            raise ValueError("Unexpected transfer topology")
        m.eq_data[:] = self.model.eq_data
        src = m.joint("object0:joint").dofadr[0]
        for name in NAMES[1:]:
            idx = m.joint(name + ":joint").dofadr[0]
            m.dof_damping[idx : idx + 6] = m.dof_damping[src : src + 6]
        self.env.initial_qpos = np.r_[self.env.initial_qpos, m.qpos0[-21:]]
        self.env.initial_qvel = np.r_[self.env.initial_qvel, np.zeros(18)]
        self.model = self.env.model = self.env.mujoco_renderer.model = m
        self.data = self.env.data = self.env.mujoco_renderer.data = mj.MjData(m)
        self._style()
        self.bodies = np.array([m.body(k).id for k in NAMES])
        self.geoms = np.array([m.geom(k).id for k in NAMES])
        self.hook = self._instrument
        self.capture = None

    def setup(self, t, angles, shifts):
        self.reset_layout(t)
        self.model.geom("object3").rgba[:] = np.r_[t.colors[3] / 255.0, 1.0]
        self.model.geom("object3").friction[0] = t.case.friction
        q = self.data.joint("object3:joint")
        q.qpos[:] = np.r_[t.xy[3], self.table, 1, 0, 0, 0]
        q.qvel[:] = 0
        for suffix, angle, x in zip(("", "2"), angles, shifts, strict=True):
            shield = self.model.body("shield" + suffix)
            a = np.deg2rad(angle)
            shield.pos[:] = self.pick + [
                x * np.cos(a) + 0.159 * np.sin(a),
                x * np.sin(a) - 0.159 * np.cos(a),
                0.069,
            ]
            shield.quat[:] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        mj.mj_forward(self.model, self.data)
        self.obs = self.env._get_obs()["observation"].copy()

    def score(self):
        track = np.stack([self.fork_xyz, *self.track[self.fork_steps :]])
        gap = np.asarray(self.rows[self.fork_steps :])[:, 6:8].sum(1)
        return tuple(grade(track, gap, j, self.goal, self.table) for j in range(4))
