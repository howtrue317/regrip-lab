"""Two-angle camera alignment from four visible dots on a simulated calibration jig.

The camera orbits a known anchor with known standoff, roll and field of view.
This constrained fit does not solve general hand-eye calibration.
"""

import numpy as np

# World XY positions in mm relative to the jig center. Order follows image quadrants.
DOTS = np.array([[-70.0, 80.0], [70.0, 80.0], [-70.0, -80.0], [70.0, -80.0]])
SIDE = 160


def project(yaw, pitch):
    """Predicted dot centers [batch, four, (column,row)] for candidate mounts."""
    az = np.deg2rad(90 + np.asarray(yaw).reshape(-1, 1))
    el = np.deg2rad(55 - np.asarray(pitch).reshape(-1, 1))
    x, y = DOTS.T
    along = x * np.cos(az) + y * np.sin(az)
    right = x * np.sin(az) - y * np.cos(az)
    up = along * np.sin(el) - 32 * np.cos(el)
    depth = 344 + along * np.cos(el) + 32 * np.sin(el)
    f = SIDE / 2 / np.tan(np.deg2rad(22.5))
    return (SIDE - 1) * 0.5 + f * np.stack([right, -up], axis=2) / depth[:, :, None]


def estimate(plate):
    """No episode metadata or object labels are available to this estimator."""
    if plate.shape != (SIDE, SIDE, 3):
        raise ValueError("Expected one RGB image of the jig")
    row, col = np.where(plate.mean(2) > 100)
    quadrants = (row >= SIDE // 2) * 2 + (col >= SIDE // 2)
    centers = []
    for i in range(4):
        mask = quadrants == i
        if not 5 <= mask.sum() <= 110:
            raise ValueError("Calibration rejected: missing or ambiguous dot")
        centers.append([col[mask].mean(), row[mask].mean()])
    a = b = 0.0
    for span, step in ((20, 2), (2, 0.2), (0.2, 0.02)):
        search = np.arange(-span, span + 0.1 * step, step)
        aa, bb = np.meshgrid(a + search, b + search)
        err = np.square(project(aa, bb) - centers).sum(2).mean(1)
        best = err.argmin()
        a, b = aa.flat[best], bb.flat[best]
    rms = float(np.sqrt(err[best]))
    if rms > 0.8 or abs(a) > 20 or abs(b) > 15:
        raise ValueError("Calibration rejected: poor fit or out-of-range mount")
    return float(a), float(b), rms


def render_jig(sensor, cell):
    """Separate, uncluttered calibration exposure, before picking the block."""
    import mujoco as mj

    cam = sensor.cam
    cam.lookat[:] = [1.33, 0.75, cell.table + 0.032]
    cam.distance = 0.344
    cam.azimuth = 90 + cell.case.yaw
    cam.elevation = -55 + cell.case.pitch
    sensor.renderer.update_scene(cell.data, camera=cam)
    sc = sensor.renderer.scene
    sc.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
    sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    sc.ngeom = 0
    for x, y in DOTS:
        g = sc.geoms[sc.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_SPHERE,
            np.array([0.006] * 3),
            np.array([1.33 + x * 0.001, 0.75 + y * 0.001, cell.table]),
            np.eye(3).ravel(),
            np.array([1, 1, 1, 1], np.float32),
        )
        g.emission = 1.0
        sc.ngeom += 1
    return sensor.renderer.render().copy()
