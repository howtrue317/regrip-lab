"""Back-project a color centroid into a table-plane correction, in millimetres."""

import numpy as np

BOUNDS = np.array([90.0, 135.0])


def features(rgb, yaw, pitch, trace):
    """Yaw/pitch are camera-mount calibration offsets, never the injected pick bias."""
    return project_mask(red_mask(rgb), yaw, pitch, trace)


def red_mask(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    return (r > 85) & (r > g * 1.26) & (r > b * 1.9)


def project_mask(mask, yaw, pitch, trace):
    """Unmodified v1 projection and sparse-mask fallback for any visible mask."""
    rows, cols = np.nonzero(mask)
    if len(rows) < 7:
        return np.array([0.0, 80.0]), np.zeros(14, dtype=np.float32)
    # Vertical field of view 45 deg. Camera tracks 32 mm above nominal cube COM.
    focal = 32 / np.tan(np.deg2rad(22.5))
    u, v = (cols.mean() - 31.5) / focal, (31.5 - rows.mean()) / focal
    az, down = np.deg2rad([90 + yaw, 55 - pitch])
    s, c = np.sin(down), np.cos(down)
    depth = (344 * s + 32) / (s - v * c)
    forward = depth * (c + v * s) - 344 * c
    right = depth * u
    dx = forward * np.cos(az) + right * np.sin(az)
    dy = forward * np.sin(az) - right * np.cos(az)
    raw = np.clip([dx, dy], -BOUNDS, BOUNDS)
    geometry = np.array(
        [
            *list(raw / 100),
            u * 4,
            v * 4,
            len(rows) / 200,
            np.ptp(cols) / 15,
            np.ptp(rows) / 15,
            cols.std() / 5,
            rows.std() / 5,
            (cols.mean() - cols.min()) / 10,
            (rows.mean() - rows.min()) / 10,
            yaw / 15,
            pitch / 10,
            trace[-1, :2].sum() / 100,
        ],
        dtype=np.float32,
    )
    return raw, geometry


def clamp(raw, extra=None):
    if extra is not None:
        raw = raw + np.clip(extra, -18.0, 18.0)
    return np.clip(raw, -BOUNDS, BOUNDS) * 0.001
