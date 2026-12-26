"""Frozen pixel features and a training-only ridge head for UR5-Fail execution."""

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def flat(x):
    return x.reshape(len(x), -1)


def local_change(patches, ids):
    """Return a change-weighted descriptor and spatial change map for each camera."""
    foreground, maps = [], []
    for start in range(0, len(ids), 16):
        pair = patches[ids[start : start + 16]].astype(np.float32)
        before, after = pair[:, 0], pair[:, 1]
        delta = after - before
        energy = 0.5 * np.sum(delta**2, axis=-1)
        # Use the most changed quarter of patch locations, with per-view weights.
        weights = np.maximum(energy - np.quantile(energy, 0.75, axis=2, keepdims=True), 0)
        weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-8)
        pool = np.einsum("bvn,bvnc->bvc", weights, after)
        motion = np.einsum("bvn,bvnc->bvc", weights, delta)
        foreground.append(np.concatenate([unit(pool), unit(motion)], axis=2))
        maps.append(energy.reshape(len(pair), 3, 8, 2, 8, 2).mean(axis=(3, 5)))
    return np.concatenate(foreground), np.concatenate(maps)


def features(cache):
    """Only numeric pixel features enter this function. Indexes gather frames."""
    n = len(cache["ids"])
    ids = cache["ids"]
    if ids.shape != (n, 2, 3):
        raise ValueError("Expect pre/post × three views")
    cls = unit(cache["cls"][ids].astype(float))
    start, end = cls[:, 0], cls[:, 1]
    change = end - start
    pool, spatial = local_change(cache["patch"], ids)
    rgb = cache["rgb"][ids].astype(float) / 255.0
    return {
        "end0": end[:, 0],
        "end1": end[:, 1],
        "end2": end[:, 2],
        "end_all": flat(end),
        "rgb_delta": flat(rgb[:, 1] - rgb[:, 0]),
        "change": flat(change),
        "change_unit": flat(unit(change)),
        "change_mean": change.mean(axis=1),
        "temporal": np.column_stack([flat(end), flat(change)]),
        "patch_map": flat(spatial).astype(float),
        "local": flat(pool),
        "local_mean": pool.mean(axis=1),
        "context": np.column_stack([flat(end), flat(change), flat(pool)]),
    }


def ridge(x, y):
    a = np.asarray(x, float)
    labels = np.asarray(y, int)
    if (
        a.ndim != 2
        or labels.shape != (len(a),)
        or not np.isfinite(a).all()
        or set(labels) != {0, 1}
    ):
        raise ValueError("Invalid training matrix")
    center = a.mean(axis=0)
    scale = float(np.sqrt(np.sum((a - center) ** 2) / len(a)))
    if scale < 1e-8:
        raise ValueError("Constant visual feature")
    z = (a - center) / scale
    target = 2 * labels - 1.0
    intercept = target.mean()
    kernel = z @ z.T + np.eye(len(a))
    w = z.T @ np.linalg.solve(kernel, target - intercept)
    return dict(center=center, scale=scale, coef=w, intercept=intercept)


def apply_ridge(model, x):
    return (x - model["center"]) @ model["coef"] / model["scale"] + model["intercept"]
