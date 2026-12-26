"""Frozen pixel features and a training-only ridge head for UR5-Fail execution."""

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def flat(x):
    return x.reshape(len(x), -1)


def features(cache):
    """Only numeric pixel features enter this function. Indexes gather frames."""
    n = len(cache["ids"])
    ids = cache["ids"]
    if ids.shape != (n, 2, 3):
        raise ValueError("Expect pre/post × three views")
    cls = unit(cache["cls"][ids].astype(float))
    end = cls[:, 1]
    return {"end0": end[:, 0], "end1": end[:, 1], "end2": end[:, 2], "end_all": flat(end)}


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
