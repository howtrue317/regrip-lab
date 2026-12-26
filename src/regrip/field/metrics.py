"""Small-sample binary comparisons. 'Positive' always means task failure."""

import numpy as np


def vectors(y, score):
    y, score = np.asarray(y), np.asarray(score, float)
    if y.ndim != 1 or not len(y) or y.shape != score.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected aligned binary outcomes and one score per row")
    if not np.isfinite(score).all():
        raise ValueError("Scores must be finite")
    return y.astype(int), score


def cutpoint(y, score):
    y, s = vectors(y, score)
    pos, neg = y.sum(), len(y) - y.sum()
    if not pos or not neg:
        raise ValueError("Threshold selection requires both classes")
    cuts = np.r_[np.unique(s), np.nextafter(s.max(), np.inf)]
    flagged = s[None, :] >= cuts[:, None]
    tp = flagged[:, y == 1].sum(axis=1)
    fp = flagged[:, y == 0].sum(axis=1)
    # Exact integer objective is equivalent to BA. Fewer false alarms win ties.
    i = np.lexsort((np.abs(cuts), fp, fp * pos - tp * neg))[0]
    return float(cuts[i])


def metrics(y, score, threshold):
    y, s = vectors(y, score)
    flag = s >= threshold
    p, n = s[y == 1], s[y == 0]
    tp = int(flag[y == 1].sum())
    fp = int(flag[y == 0].sum())
    result = dict(
        n=len(y),
        failures=len(p),
        tp=tp,
        fp=fp,
        fn=len(p) - tp,
        tn=len(n) - fp,
        recall=tp / len(p) if len(p) else None,
        specificity=1 - fp / len(n) if len(n) else None,
        balanced_accuracy=None,
        auroc=None,
    )
    if len(p) and len(n):
        result["balanced_accuracy"] = (result["recall"] + result["specificity"]) / 2
        diff = p[:, None] - n
        result["auroc"] = float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size)
    return result


def paired(y, baseline, candidate, groups, *, draws=5000, seed=137):
    """Bootstrap blocks with replacement, always preserving the two decisions."""
    y, b = vectors(y, baseline)
    _, c = vectors(y, candidate)
    if len(groups) != len(y) or not np.isin([b, c], (0, 1)).all():
        raise ValueError("Require binary calls on identical rows and one group per row")
    keys, inv = np.unique(groups, return_inverse=True)
    gain = (c == y).astype(int) - (b == y).astype(int)
    totals = np.stack(
        [
            np.bincount(inv, weights=w, minlength=len(keys))
            for w in (y, 1 - y, y * gain, (1 - y) * gain)
        ],
        axis=1,
    )
    rng = np.random.default_rng(seed)
    deltas = []
    for start in range(0, draws, 256):
        count = min(256, draws - start)
        ids = rng.integers(len(keys), size=(count, len(keys)))
        pos, neg, gp, gn = totals[ids].sum(axis=1).T
        ok = (pos > 0) & (neg > 0)
        deltas.extend((0.5 * (gp[ok] / pos[ok] + gn[ok] / neg[ok])).tolist())
    low, high = np.quantile(deltas, [0.025, 0.975]).tolist() if deltas else (None, None)
    change = (
        float((gain[y == 0].mean() + gain[y == 1].mean()) / 2) if len(np.unique(y)) == 2 else None
    )
    return dict(
        groups=len(keys),
        draws=draws,
        valid_draws=len(deltas),
        seed=seed,
        corrected=int(sum(gain == 1)),
        regressed=int(sum(gain == -1)),
        delta=change,
        low=low,
        high=high,
    )


def logistic(x, y):
    """Class-balanced ridge logistic regression, fitted only on training episodes."""
    x = np.asarray(x, float)
    y, _ = vectors(y, x[:, 0])
    if len(np.unique(y)) != 2 or not np.isfinite(x).all():
        raise ValueError("Need finite inputs and both training classes")
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-7] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    weights = len(y) / (2 * np.bincount(y)[y])
    coef = np.zeros(z.shape[1])
    penalty = np.eye(z.shape[1])
    penalty[0, 0] = 0
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(z @ coef, -40, 40)))
        grad = z.T @ (weights * (p - y)) + penalty @ coef
        hess = z.T @ ((weights * p * (1 - p))[:, None] * z) + penalty
        step = np.linalg.solve(hess, grad)
        coef -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return {"center": center, "scale": scale, "coef": coef}


def apply_logistic(model, x):
    w = model["coef"]
    return w[0] + ((np.asarray(x) - model["center"]) / model["scale"]) @ w[1:]
