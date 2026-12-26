"""Offscreen MuJoCo sensors. No access to the cube pose or the true bias."""

import mujoco as mj
import numpy as np

from .protocol import PIXELS


class Camera:
    def __init__(self, cell, *, width=PIXELS, height=PIXELS):
        self.renderer = mj.Renderer(cell.model, width=width, height=height)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.opts = mj.MjvOption()
        mj.mjv_defaultOption(self.opts)
        # Hide the large green skybox rather than editing upstream assets.
        self.opts.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.renderer.close()

    def _view(self, cell):
        self.renderer.update_scene(cell.data, camera=self.cam, scene_option=self.opts)
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
        self.renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        return self.renderer.render().copy()

    def observe(self, cell, *, azimuth_offset=0.0) -> np.ndarray:
        # A simulated inspection camera tracking the gripper, not the object.
        self.cam.lookat[:] = [*cell.obs[:2], cell.table + 0.032]
        self.cam.distance = 0.344
        self.cam.azimuth = 90 + cell.case.yaw + azimuth_offset
        self.cam.elevation = -55 + cell.case.pitch
        return self._view(cell)

    def overview(self, cell) -> np.ndarray:
        self.cam.lookat[:] = [1.338, 0.75, 0.481]
        self.cam.distance = 0.803
        self.cam.azimuth = 127
        self.cam.elevation = -35
        return self._view(cell)
