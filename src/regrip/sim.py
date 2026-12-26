"""A forkable Fetch workcell. Privileged state is kept on the simulator side."""

from collections.abc import Callable
from dataclasses import dataclass

import gymnasium as gym
import gymnasium_robotics
import mujoco as mj
import numpy as np

from .protocol import ACTIONS, ENV, HISTORY, HOLD, MAX_STILL, OFFSETS, RADIUS, RELEASE_GAP, Case

gym.register_envs(gymnasium_robotics)
STATE = mj.mjtState.mjSTATE_INTEGRATION


@dataclass(frozen=True)
class Checkpoint:
    """Valid within the parent episode only; model parameters do not change."""

    state: np.ndarray
    observation: np.ndarray
    steps: int
    seed: int


@dataclass(frozen=True)
class Outcome:
    success: bool
    distance_mm: float
    steps: int
    lifted: bool
    stable: bool
    released: bool
    path_m: float
    failure: str


class Cell:
    """One pickup, an immutable decision point, then at most one regrasp."""

    def __init__(self):
        # Custom horizon and stricter goal; these are not scores on the stock task.
        self.env = gym.make(ENV).unwrapped
        self.model, self.data = self.env.model, self.env.data
        self.table = float(self.env.height_offset)
        self.hook: Callable | None = None
        self.rows: list[np.ndarray] = []
        self.steps = 0
        self._style()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.env.close()

    def _style(self):
        m = self.model
        m.mat("table_mat").rgba[:] = [0.19, 0.245, 0.31, 1.0]
        m.mat("floor_mat").rgba[:] = [0.055, 0.083, 0.13, 1.0]
        m.geom_rgba[m.geom_bodyid == m.body("robot0:mocap").id, 3] = 0
        m.geom("object0").matid[0] = -1
        m.site("object0").rgba[3] = 0
        target = m.site("target0")
        target.type[0] = mj.mjtGeom.mjGEOM_CYLINDER
        target.size[:] = [0.038, 0.0008, 0]
        target.rgba[:] = [0.11, 0.9, 0.73, 0.9]
        m.vis.headlight.ambient[:] = [0.25, 0.25, 0.25]
        m.vis.headlight.diffuse[:] = [0.48, 0.48, 0.48]
        m.vis.global_.offwidth = 720
        m.vis.global_.offheight = 540

    def reset(self, case: Case):
        self.case = case
        self.steps = 0
        self.rows = []
        m = self.model
        for name in ("object0", "robot0:l_gripper_finger_link", "robot0:r_gripper_finger_link"):
            m.geom(name).friction[0] = case.friction
        m.geom("object0").rgba[:3] = case.tint
        m.light_diffuse[0, :] = case.luminance * 0.55
        self.obs = self.env.reset(seed=case.seed)[0]["observation"].copy()
        # The stock detector is replaced by a noisy one-shot pose proposal.
        self.start = self.obs[3:6].copy()
        self.pick = self.start.copy()
        self.pick[:2] += case.bias
        self.pick[2] = self.table
        # Transport to the opposite half of the table, never a trivial start-at-goal.
        rng = np.random.default_rng([case.seed, 801])
        self.goal = np.array([1.33, 0.75, self.table])
        self.goal[:2] += [0.065, 0.093] * np.sign(self.goal[:2] - self.start[:2])
        self.goal[:2] += rng.uniform(-0.021, 0.021, 2)
        self.env.goal = self.goal.copy()
        target_xyz = self.goal.copy()
        target_xyz[2] -= 0.024
        m.site("target0").pos[:] = target_xyz - self.data.body("floor0").xpos
        mj.mj_forward(m, self.data)

    def _move(self, target, aperture: float, steps: int, phase: str, speed=0.85):
        for _ in range(steps):
            # Only grip pose is read by the servo. No object pose feedback.
            delta = np.clip((target - self.obs[:3]) * 28, -speed, speed)
            u = np.array([*delta, aperture], dtype=np.float64)
            self.obs = self.env.step(u)[0]["observation"].copy()
            self.steps += 1
            self.rows.append(np.r_[self.obs[:6], self.obs[9:11], u])
            if self.hook is not None:
                self.hook(self, phase)

    def _grasp(self, xyz, *, probe=False):
        depth = self.case.hover if probe else 0.002
        closure = 1.0 if probe and self.case.open_loop_fault else -1.0
        self._move(xyz + [0, 0, 0.11], 1.0, 10, "align")
        self._move(xyz + [0, 0, depth], 1.0, 8, "lower")
        self._move(xyz + [0, 0, depth], closure, 5, "close")
        self._move(xyz + [0, 0, 0.085], closure, 8, "lift", 0.52)

    def probe(self) -> Checkpoint:
        self._grasp(self.pick, probe=True)
        # Canonicalize derived quantities (contacts, frame transforms) for replay.
        mj.mj_forward(self.model, self.data)
        self.obs = self.env._get_obs()["observation"].copy()
        state = np.empty(mj.mj_stateSize(self.model, STATE))
        mj.mj_getState(self.model, self.data, state, STATE)
        state.flags.writeable = False
        obs = self.obs.copy()
        obs.flags.writeable = False
        return Checkpoint(state, obs, self.steps, self.case.seed)

    def restore(self, cp: Checkpoint):
        if cp.seed != self.case.seed or len(self.rows) < cp.steps:
            raise ValueError("Checkpoint does not belong to this episode")
        mj.mj_setState(self.model, self.data, cp.state, STATE)
        mj.mj_forward(self.model, self.data)
        self.obs = cp.observation.copy()
        self.steps = cp.steps
        del self.rows[cp.steps :]

    def history(self) -> np.ndarray:
        """Proprioception and jaw command only. No cube, seed, or fault labels."""
        x = np.asarray(self.rows[-HISTORY:])
        return np.column_stack(
            [
                x[:, 6:8] * 1e3,
                (x[:, :2] - self.pick[:2]) * 1e3,
                (x[:, 2] - self.table) * 1e3,
                x[:, 11],
            ]
        ).astype(np.float32)

    def finish(self, action: int) -> Outcome:
        if not 0 <= action < len(ACTIONS):
            raise ValueError("Invalid skill")
        return self.execute(OFFSETS[action] if action else None)

    def execute(self, offset) -> Outcome:
        """A bounded XY correction with the same motion and budget as retry."""
        if offset is not None:
            offset = np.asarray(offset, dtype=float)
            if (
                offset.shape != (2,)
                or not np.isfinite(offset).all()
                or (np.abs(offset) > [0.090, 0.135]).any()
            ):
                raise ValueError("Correction outside the simulation workspace")
            # Open at the old pose; moving sideways with a held cube is not a retry.
            self._move(self.pick + [0, 0, 0.085], 1.0, 5, "release")
            self._grasp(self.pick + [*offset, 0])
        self._move(self.goal + [0, 0, 0.085], -1.0, 17, "transfer", 0.78)
        self._move(self.goal + [0, 0, 0.009], -1.0, 7, "lower", 0.55)
        self._move(self.goal + [0, 0, 0.009], 1.0, 5, "place")
        self._move(self.goal + [0, 0, 0.107], 1.0, 10, "retreat")
        return self.score()

    def score(self) -> Outcome:
        x = np.asarray(self.rows)
        if not np.isfinite(x).all():
            raise FloatingPointError("Non-finite trajectory")
        end = x[-HOLD:, 3:6]
        d = np.linalg.norm(end - self.goal, axis=1)
        stable = bool(np.linalg.norm(np.diff(end, axis=0), axis=1).max() < MAX_STILL)
        lifted = bool(np.max(x[:, 5]) > self.table + 0.050)
        released = bool(np.min(x[-HOLD:, 6:8].sum(1)) > RELEASE_GAP)
        on_target = bool(np.all(d <= RADIUS))
        failure = next(
            (
                reason
                for ok, reason in [
                    (lifted, "not_lifted"),
                    (released, "not_released"),
                    (stable, "unstable"),
                    (on_target, "off_target"),
                ]
                if not ok
            ),
            "ok",
        )
        return Outcome(
            failure == "ok",
            float(d[-1] * 1e3),
            self.steps,
            lifted,
            stable,
            released,
            float(np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1).sum()),
            failure,
        )
