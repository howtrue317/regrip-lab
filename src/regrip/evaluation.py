"""Paired off-policy evaluation with complete action outcomes per decision."""

import csv
from pathlib import Path

import numpy as np

from .baselines import baselines
from .data import digest, read_split, write_json
from .protocol import ACTIONS, GROUPS, VERSION

BOOTSTRAPS = 4000


def select(y, action):
    return y[np.arange(len(y)), action]


def paired_interval(groups, a, b, *, repeats=BOOTSTRAPS, seed=723):
    """Percentile bootstrap, resampling whole scenes within stress strata."""
    delta = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(seed)
    totals = np.zeros(repeats, dtype=float)
    for group in np.unique(groups):
        d = delta[groups == group]
        idx = rng.integers(len(d), size=(repeats, len(d)))
        totals += d[idx].sum(1)
    lo, hi = np.quantile(totals / len(delta), [0.025, 0.975])
    return dict(
        delta=float(delta.mean()),
        low=float(lo),
        high=float(hi),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        ties=int((delta == 0).sum()),
    )


def rate(x):
    return float(np.mean(x)) if len(x) else None


def measurements(d, action, probs=None):
    y = d["outcomes"]
    success = select(y, action)
    first = y[:, 0].astype(bool)
    fixable = (~first) & (y.max(axis=1) > 0)
    fail = select(d["fail"], action)
    steps = select(d["steps"], action)
    tags, counts = np.unique(fail, return_counts=True)
    return dict(
        n=len(action),
        hits=int(success.sum()),
        success=rate(success),
        recovery=rate(success[~first]),
        fixable_success=rate(success[fixable]),
        harmed=int((first & (success == 0)).sum()),
        retry=rate(action != 0),
        mean_steps=rate(steps),
        mean_path_m=rate(select(d["path_m"], action)),
        failure={str(k): int(n) for k, n in zip(tags, counts) if k != "ok"},
        choices=dict(zip(ACTIONS, map(int, np.bincount(action, minlength=len(ACTIONS))))),
        brier=float(np.mean((probs - y) ** 2)) if probs is not None else None,
        strata={g: rate(success[d["group"] == g]) for g in GROUPS},
    )


def evaluate_split(d, models):
    from .learning import choose, predict

    x, t = d["rgb"], d["trace"]
    actions = baselines(x, t)
    probs = {}
    for name, net in models.items():
        probs[name] = predict(net, x, t)
        actions[name] = choose(probs[name])
    y = d["outcomes"]
    # Bound only. argmax picks the first successful option (carry is cheapest).
    actions["oracle"] = y.argmax(axis=1)
    scores = {k: measurements(d, v, probs.get(k)) for k, v in actions.items()}
    ref = select(y, actions["fusion"])
    paired = {
        k: paired_interval(d["group"], ref, select(y, v))
        for k, v in actions.items()
        if k not in ("fusion", "oracle")
    }
    out = dict(
        scenes=len(y),
        initial_misses=int((y[:, 0] == 0).sum()),
        recoverable=int(((y[:, 0] == 0) & (y.max(axis=1) > 0)).sum()),
        policies=scores,
        fusion_minus=paired,
    )
    rows = []
    for j in range(len(y)):
        r = {"split": str(d["split"]), "seed": int(d["seed"][j]), "group": d["group"][j]}
        for i, a in enumerate(ACTIONS):
            r[f"ok_{a}"] = int(y[j, i])
            r[f"mm_{a}"] = d["miss_mm"][j, i]
            r[f"p_{a}"] = round(float(probs["fusion"][j, i]), 6)
        for k, v in actions.items():
            r[k] = ACTIONS[v[j]]
        r["failure"] = d["fail"][j, actions["fusion"][j]]
        rows.append(r)
    return out, rows


def evaluate(data, folder, out):
    from .learning import MODES, configure, load_model

    configure(0)
    out, folder = Path(out), Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    models = {m: load_model(folder / f"{m}.npz") for m in MODES}
    if not all(net.mode == k for k, net in models.items()):
        raise ValueError("Wrong model files")
    result = {
        "protocol": VERSION,
        "bootstrap_draws": BOOTSTRAPS,
        "splits": {},
        "weights": {k: digest(folder / f"{k}.npz") for k in MODES},
    }
    all_rows = []
    for split in ("test", "shift"):
        scene = read_split(data, split)
        stats, rows = evaluate_split(scene, models)
        stats["dataset_sha256"] = digest(Path(data) / f"{split}.npz")
        result["splits"][split] = stats
        all_rows.extend(rows)
        print(split, " ".join(f"{k}={m['success']:.2%}" for k, m in stats["policies"].items()))
    with (out / "decisions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    write_json(out / "metrics.json", result)
    return result
