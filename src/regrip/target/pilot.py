"""First development pass. Preserve the errors before learning the new projector."""

import argparse
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from ..geometry import clamp
from ..variation.policy import RecoveryPolicy
from .collect import load
from .perception import color_match, estimate
from .physics import evaluate
from .retrieval import write_records
from .world import VIEWS


def masks(d):
    import torch

    from ..learning import configure
    from .segment import infer, read

    configure(0)
    net = read()
    torch.set_num_threads(3)
    p = np.stack(
        [
            infer(net, np.repeat(d["rgb"][:, k], 3, axis=0), d["swatches"].reshape(-1, 3))
            for k in range(len(VIEWS))
        ],
        axis=1,
    )
    torch.set_num_threads(1)
    return p


def baseline(d):
    old = RecoveryPolicy()
    p = masks(d)
    choices = []
    errors = []
    for i, seed in enumerate(d["seed"]):
        first = d["rgb"][i, 0]
        params = d["yaw"][i], d["pitch"][i], d["trace"][i]
        prior = old.decide(first, *params).correction_m
        if prior is None:
            raise ValueError("The experiment deliberately uses open probes")
        items = []
        for j in range(3):
            true = 1000 * (d["xyz"][i, j, :2] - d["pick"][i, :2])
            color = color_match(first, d["swatches"][i, j])
            visible = d["labels"][i, 0] == j + 1
            estimates = {
                name: estimate(old.net, x, *params)
                for name, x in (("color", color), ("visible", visible))
            }
            a = [
                estimate(old.net, p[3 * i + j, k], *params, angle=angle)
                for k, angle in enumerate(VIEWS)
            ]
            estimates.update(zip(("front", "back", "right", "left"), a, strict=True))
            estimates["sparse"] = (
                a[1] if a[0].support < 80 and a[1].support > a[0].support else a[0]
            )
            estimates["larger"] = max(a[:2], key=lambda x: x.support)
            offsets = {name: clamp(q.center) * 1000 for name, q in estimates.items()}
            items.append(dict(legacy=1000 * prior, **offsets, oracle=true))
            errors.append(
                dict(
                    seed=seed,
                    query=j,
                    support=a[0].support,
                    visible=int(visible.sum()),
                    requested=int(a[0].support < 80),
                    iou=round(
                        float((visible & a[0].mask).sum() / max(1, (visible | a[0].mask).sum())), 6
                    ),
                    **{
                        name + "_mm": round(float(np.linalg.norm(x - true)), 4)
                        for name, x in offsets.items()
                    },
                )
            )
        choices.append(items)
    return choices, errors


def metrics(rows, errors):
    scores = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        g = [r for r in rows if r["method"] == name]
        info = {k: sum(int(r[k]) for r in g) for k in ("clean", "placed", "wrong", "disturbed")}
        if name + "_mm" in errors[0]:
            e = np.array([float(r[name + "_mm"]) for r in errors])
            info.update(
                median_mm=round(float(np.median(e)), 4),
                p95_mm=round(float(np.quantile(e, 0.95)), 4),
                above_18mm=int((e > 18).sum()),
            )
        scores[name] = info
    return dict(
        queries=len(errors), sparse_reads=sum(int(r["requested"]) for r in errors), scores=scores
    )


def run(root, out, workers):
    data = load("dev", root)
    proposals, diagnostics = baseline(data)
    path = Path(out) / "pilot.csv"
    write_records(path.with_name("localization.csv"), diagnostics)
    rows = evaluate(data, "dev", proposals, workers)
    write_records(path, rows)
    summary = metrics(rows, diagnostics)
    write_json(
        path.with_suffix(".json"),
        dict(
            **summary, sha256=digest(path), diagnostics=digest(path.with_name("localization.csv"))
        ),
    )
    for name, results in summary["scores"].items():
        print(name, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="runs/v3")
    p.add_argument("--out", default="results/target")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.out, args.workers)
