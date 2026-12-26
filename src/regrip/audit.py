"""Independent evaluation of continuous vs. fixed-offset recovery."""

import csv
from pathlib import Path

import numpy as np

from .baselines import baselines, is_holding
from .data import digest, read_split, write_json
from .evaluation import paired_interval, rate
from .geometry import clamp, features
from .protocol import ACTIONS, GROUPS, VERSION, make_case
from .sim import Cell

METHODS = ("carry", "retry", "color", "fusion", "fixed_oracle", "plane", "residual")


def summary(d, records):
    y = d["outcomes"]
    groups = d["group"]
    missed = y[:, 0] == 0
    scores = {}
    success = {}
    for k in METHODS:
        ok = np.array([r[f"{k}_ok"] for r in records])
        success[k] = ok
        scores[k] = dict(
            hits=int(ok.sum()),
            success=rate(ok),
            recovery=rate(ok[missed]),
            spoiled=int(((ok == 0) & (~missed)).sum()),
            mean_steps=rate([r[f"{k}_steps"] for r in records]),
            strata={g: rate(ok[groups == g]) for g in GROUPS},
        )
    comparisons = {}
    for target, refs in [
        ("plane", ("color", "fusion", "fixed_oracle", "retry")),
        ("residual", ("plane", "color", "fusion", "fixed_oracle", "retry")),
    ]:
        for ref in refs:
            comparisons[f"{target}_minus_{ref}"] = paired_interval(
                groups, success[target], success[ref]
            )
    return dict(
        n=len(groups), initial_misses=int(missed.sum()), policies=scores, paired=comparisons
    )


def audit_split(data, models, split):
    from .learning import choose, load_model, predict
    from .residual import correct, load_residual

    d = read_split(data, split)
    models = Path(models)
    fixed = baselines(d["rgb"], d["trace"])
    fixed["fusion"] = choose(predict(load_model(models / "fusion.npz"), d["rgb"], d["trace"]))
    fixed["fixed_oracle"] = d["outcomes"].argmax(axis=1)
    net = load_residual(models / "residual.npz")
    held = is_holding(d["trace"])
    records = []
    with Cell() as cell:
        for i, seed in enumerate(d["seed"]):
            case = make_case(split, i)
            cell.reset(case)
            cp = cell.probe()
            if not np.allclose(cell.history(), d["trace"][i], atol=0.001):
                raise ValueError("Audit must rerun on matching simulator build")
            row = dict(split=split, seed=int(seed), group=case.group)
            for k in ("carry", "retry", "color", "fusion", "fixed_oracle"):
                a = fixed[k][i]
                row[k + "_action"] = ACTIONS[a]
                row[k + "_ok"] = int(d["outcomes"][i, a])
                row[k + "_steps"] = int(d["steps"][i, a])
            raw, obs = features(d["rgb"][i], case.yaw, case.pitch, d["trace"][i])
            extra = correct(net, obs) if obs[4] > 0 else None
            for k, correction in [("plane", None), ("residual", extra)]:
                offset = None if held[i] else clamp(raw, correction)
                cell.restore(cp)
                outcome = cell.execute(offset)
                if offset is None and outcome.success != d["outcomes"][i, 0]:
                    raise ValueError("Carry branch replay mismatch")
                row[k + "_dx_mm"] = "" if held[i] else round(float(offset[0] * 1000), 3)
                row[k + "_dy_mm"] = "" if held[i] else round(float(offset[1] * 1000), 3)
                row[k + "_mm"] = round(outcome.distance_mm, 3)
                row[k + "_ok"] = int(outcome.success)
                row[k + "_steps"] = outcome.steps
                row[k + "_failure"] = outcome.failure
            records.append(row)
    return summary(d, records), records


def audit(data, models, out):
    from .learning import configure

    configure(0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = dict(
        protocol=VERSION,
        splits={},
        weights={name: digest(Path(models) / f"{name}.npz") for name in ("fusion", "residual")},
    )
    all_rows = []
    for split in ("audit", "audit_shift"):
        stats, rows = audit_split(data, models, split)
        stats["dataset_sha256"] = digest(Path(data) / f"{split}.npz")
        result["splits"][split] = stats
        all_rows += rows
        print(
            split,
            " ".join(f"{k}={m['success']:.2%}" for k, m in stats["policies"].items()),
            flush=True,
        )
    with (out / "audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    write_json(out / "audit.json", result)
    return result
