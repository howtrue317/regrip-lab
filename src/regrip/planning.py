"""Use a frozen forecast to choose one fixed recovery. No threshold search."""

import csv
from pathlib import Path

import numpy as np
import torch

from .baselines import color_servo, is_holding
from .data import digest, read_split, write_json
from .evaluation import measurements, paired_interval, select
from .forecast import SEEDS, encode, restore
from .futures import HORIZONS
from .learning import choose, configure, load_model, predict
from .protocol import ACTIONS


def plan(gap_history, predicted_lift_mm):
    """If holding, carry. Else pick the retry with the largest predicted lift."""
    z = np.asarray(predicted_lift_mm)
    if z.shape != (len(gap_history), len(ACTIONS) - 1) or not np.isfinite(z).all():
        raise ValueError("Expected finite lift forecasts for the five retry actions")
    return np.where(is_holding(gap_history), 0, z.argmax(axis=1) + 1)


@torch.no_grad()
def policy(encoder, heads, rgb, trace, goal_xy_mm):
    x = encode(encoder, rgb, trace, goal_xy_mm)
    ids = torch.arange(1, len(ACTIONS))
    votes = []
    for net, mu, std, _ in heads:
        pred = net((x - mu) / std, ids)
        votes.append(pred[:, :, HORIZONS.index(36), 2])
    z = torch.stack(votes).mean(0).numpy()
    return plan(trace, z), z


def study(data, targets, encoder, models, out):
    configure(0)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    net = load_model(encoder)
    sha = digest(encoder)
    files = [Path(models) / f"conditioned_{seed}.npz" for seed in SEEDS]
    heads = [restore(p, "conditioned", seed, sha) for seed, p in zip(SEEDS, files)]
    bundle = dict(encoder=sha, weights={p.stem: digest(p) for p in files}, splits={})
    rows = []
    for split in ("test", "shift"):
        d = read_split(data, split)
        # Load the command alone. Future target arrays stay outside the planner.
        with np.load(Path(targets) / f"{split}.npz", allow_pickle=False) as f:
            if not np.array_equal(d["seed"], f["seed"]) or str(f["source"]) != digest(
                Path(data) / f"{split}.npz"
            ):
                raise ValueError("Goal does not match observations")
            goal = f["goal_xy_mm"]
        rgb, trace = d["rgb"], d["trace"]
        picked, z = policy(net, heads, rgb, trace, goal)
        actions = dict(
            lift=picked, color=color_servo(rgb, trace), fusion=choose(predict(net, rgb, trace))
        )
        # Actions are final before outcomes are read.
        ok = {k: select(d["outcomes"], a) for k, a in actions.items()}
        bundle["splits"][split] = dict(
            policies={k: measurements(d, a) for k, a in actions.items()},
            lift_minus={
                k: paired_interval(d["group"], ok["lift"], ok[k]) for k in ("fusion", "color")
            },
        )
        for j, seed in enumerate(d["seed"]):
            row = dict(split=split, seed=int(seed))
            for a, v in zip(ACTIONS[1:], z[j]):
                row["lift_mm_" + a] = float(v)
            for name, action in actions.items():
                row[name] = ACTIONS[action[j]]
                row[name + "_ok"] = int(ok[name][j])
            rows.append(row)
        print(split, " ".join(f"{k}={v.mean():.2%}" for k, v in ok.items()))
    with (out / "plan.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(out / "plan.json", bundle)
