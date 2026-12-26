"""Calibrate a pointing decision using only the current frame's anonymous predictions."""

import itertools
from pathlib import Path

import numpy as np

from ..data import digest
from . import point, texture
from .retrieval import READ_COST, read_records

PILOTS = ("lmo", "ycbv", "hope_val", "hb")
MATCHERS = ("hybrid", "reject")
CUTS = (0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01)
MARGINS = (0, 0.025, 0.05, 0.10, 0.15)
REG = 0.01


def features(prediction):
    """Each entry is (grid index, peak response, gap). No identifiers or labels."""
    values = []
    for key in MATCHERS:
        _, score, gap = prediction[key]
        values.extend((score, np.log1p(50 * gap)))
    # Agreement decays on the scale of a two-patch-radius neighborhood.
    for a, b in (MATCHERS, *itertools.product(MATCHERS, ("contrast", "prototype", "hsv"))):
        u, v = divmod(prediction[a][0], point.W)
        x, y = divmod(prediction[b][0], point.W)
        values.append(1.0 / (1.0 + ((u - x) ** 2 + (v - y) ** 2) / 4.0))
    if not np.isfinite(values).all():
        raise ValueError("Point confidence requires finite scores")
    return np.array(values)


def inputs(r, view):
    return {
        m: (int(r[f"{m}_p{view}"]), float(r[f"{m}_score{view}"]), float(r[f"{m}_gap{view}"]))
        for m in (*MATCHERS, "contrast", "prototype", "hsv")
    }


def arrays(rows):
    x = np.array([[features(inputs(r, v)) for v in (1, 2)] for r in rows])
    y = np.array([[[int(r[f"{m}_hit{v}"]) for m in MATCHERS] for v in (1, 2)] for r in rows])
    return x, y


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -40, 40)))


def fit(sets):
    """Two independent binary models, equal total sample weight per collection."""
    a = np.concatenate([x.reshape(-1, x.shape[-1]) for x, _ in sets])
    y = np.concatenate([y.reshape(-1, 2) for _, y in sets])
    w = np.concatenate([np.full(len(x) * 2, 0.5 / len(x) / len(sets)) for x, _ in sets])
    mean = w @ a
    scale = np.maximum(np.sqrt(w @ (a - mean) ** 2), 1e-5)
    x = np.column_stack([np.ones(len(a)), (a - mean) / scale])
    penalty = REG * np.eye(x.shape[-1])
    penalty[0, 0] = 0
    weights = []
    for label in y.T:
        beta = np.zeros(x.shape[1])
        for _ in range(30):
            p = sigmoid(x @ beta)
            grad = x.T @ (w * (p - label)) + penalty @ beta
            hess = x.T @ ((w * p * (1 - p))[:, None] * x) + penalty
            step = np.linalg.solve(hess, grad)
            beta -= step
            if abs(step).max() < 1e-10:
                break
        else:
            raise ValueError("Logistic calibration did not converge")
        weights.append(beta)
    return dict(
        mean=mean.round(8).tolist(),
        scale=scale.round(8).tolist(),
        weights=np.array(weights).T.round(8).tolist(),
    )


def predict(model, x):
    w = np.array(model["weights"])
    norm = (x - model["mean"]) / model["scale"]
    return sigmoid(w[0] + norm @ w[1:]).round(6)


def select(probs, mode):
    if mode == "auto":
        return np.argmax(probs, axis=-1)
    return np.full(probs.shape[:-1], MATCHERS.index(mode))


def decide(model, first, acquire, *, mode, cut, margin):
    """Acquire only when warranted. Return frame, matcher, point, probability, extra reads."""

    def choose(index, response):
        p = predict(model, features(response))
        i = int(select(p, mode))
        name = MATCHERS[i]
        return index, name, response[name][0], float(p[i])

    original = choose(1, first)
    if original[3] >= cut:
        return (*original, 0)
    other = choose(2, acquire())
    best = other if other[3] > original[3] + margin else original
    return (*best, 1)


def pick(p, y, mode):
    j = select(p, mode)
    return tuple(np.take_along_axis(v, j[..., None], axis=-1)[..., 0] for v in (p, y))


def stats(y, reads, chosen):
    ok = np.where(chosen, y[:, 1], y[:, 0])
    hits, calls = int(ok.sum()), int(reads.sum())
    return dict(
        n=len(ok),
        hits=hits,
        reads=calls,
        switches=int(chosen.sum()),
        wins=int((ok > y[:, 0]).sum()),
        losses=int((ok < y[:, 0]).sum()),
        utility=round((hits - READ_COST * calls) / len(ok), 8),
    )


def route(p, cut, margin):
    reads = p[:, 0] < cut
    return reads, reads & (p[:, 1] > p[:, 0] + margin)


def reliability(p, y):
    """Brier score and ten equal-width first-frame calibration bins."""
    b = np.minimum((10 * p).astype(int), 9)
    bins = []
    err = 0.0
    for j in range(10):
        ix = b == j
        if ix.any():
            err += abs(float((p[ix] - y[ix]).sum()))
            bins.append(
                dict(
                    index=j,
                    n=int(ix.sum()),
                    hits=int(y[ix].sum()),
                    mean_p=round(float(p[ix].mean()), 6),
                )
            )
    return dict(
        brier=round(float(((p - y) ** 2).mean()), 6),
        ece=round(err / len(y), 6),
        bins=bins,
    )


def receipt(key, rows, p, y, params):
    s, gold = pick(p, y, params["mode"])
    idx = select(p, params["mode"])
    read, switch = route(s, params["cut"], params["margin"])
    decisions = []
    for i, r in enumerate(rows):
        used = int(switch[i])
        decisions.append(
            dict(
                dataset=key,
                **{k: r[k] for k in ("scene", "first", "second", "target")},
                matcher1=MATCHERS[idx[i, 0]],
                p1=float(s[i, 0]),
                read=int(read[i]),
                matcher2=MATCHERS[idx[i, 1]] if read[i] else "",
                p2=float(s[i, 1]) if read[i] else "",
                frame=used + 1,
                pixel=r[f"{MATCHERS[idx[i, used]]}_p{used + 1}"],
                first_hit=int(gold[i, 0]),
                hit=int(gold[i, used]),
            )
        )
    return decisions


def freeze(folder):
    files = {k: folder / f"{k}.csv" for k in PILOTS}
    records = {k: read_records(path) for k, path in files.items()}
    data = {k: arrays(r) for k, r in records.items()}
    folds = {}
    estimates = {}
    for key, (x, y) in data.items():
        train = [k for k in PILOTS if k != key]
        model = fit([data[k] for k in train])
        folds[key] = dict(train=train, model=model)
        estimates[key] = predict(model, x), y
    grid = []
    for mode in (*MATCHERS, "auto"):
        selected = {k: pick(p, y, mode) for k, (p, y) in estimates.items()}
        for cut, margin in itertools.product(CUTS, MARGINS):
            scores = {k: stats(y, *route(p, cut, margin)) for k, (p, y) in selected.items()}
            value = sum(r["utility"] for r in scores.values()) / len(scores)
            grid.append(
                dict(mode=mode, cut=cut, margin=margin, value=round(value, 8), scores=scores)
            )
    best = max(grid, key=lambda r: (r["value"], -sum(s["reads"] for s in r["scores"].values())))
    params = {k: best[k] for k in ("mode", "cut", "margin")}
    decisions = []
    for key, (p, y) in estimates.items():
        pred, gold = pick(p, y, params["mode"])
        folds[key]["diagnostics"] = reliability(pred[:, 0], gold[:, 0])
        decisions.extend(receipt(key, records[key], p, y, params))
    return dict(
        grid=grid,
        folds=folds,
        selected=params,
        model=fit(list(data.values())),
        regularization=REG,
        sources={
            name: digest(Path(__file__).with_name(name))
            for name in (
                "confidence.py",
                "transfer.py",
                "texture.py",
                "point.py",
                "point_rgb.py",
                "retrieval.py",
                "encode.py",
            )
        },
        holdout=texture.SOURCE,
        development={k: digest(v) for k, v in files.items()},
        cost=READ_COST,
    ), decisions
