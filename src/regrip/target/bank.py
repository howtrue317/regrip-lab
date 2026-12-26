"""Execute all distinct physical corrections once per layout, before scoring routing policies."""

import argparse
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from ..geometry import clamp, project_mask
from .collect import load
from .features import load_stats
from .perception import ROTATIONS, color_match
from .physics import evaluate
from .retrieval import write_records
from .world import VIEWS


def io_actions(d, s):
    from ..learning import configure
    from ..variation.policy import RecoveryPolicy
    from .calibration import predict, read

    configure(0)
    net = read()
    old = RecoveryPolicy()
    refined = []
    for k, angle in enumerate(VIEWS):
        refined.append(
            predict(net, s["raw"][:, :, k], s["x"][:, :, k], s["counts"][:, :, k], angle)
        )
    choices = []
    routing = []
    for i, seed in enumerate(d["seed"]):
        rgb = d["rgb"][i, 0]
        params = (d["yaw"][i], d["pitch"][i], d["trace"][i])
        legacy = old.decide(rgb, *params).correction_m
        if legacy is None:
            raise ValueError("Expected open probes")
        group = []
        for j in range(3):
            true = (d["xyz"][i, j, :2] - d["pick"][i, :2]) * 1000
            color = color_match(rgb, d["swatches"][i, j])
            basic = project_mask(color, *params)[0] if color.sum() >= 7 else np.zeros(2)
            row = dict(seed=seed, query=j, chip=d["swatches"][i, j].tobytes().hex())
            actions = dict(legacy=1000 * legacy, color=1000 * clamp(basic), oracle=true)
            for k, angle in enumerate(VIEWS):
                raw = ROTATIONS[angle] @ s["raw"][i, j, k]
                xy, u = refined[k]
                actions["raw" + str(k)] = 1000 * clamp(raw)
                actions["fit" + str(k)] = 1000 * clamp(xy[i, j])
                row["n" + str(k)] = int(s["counts"][i, j, k])
                row["risk" + str(k)] = round(float(u[i, j]), 5)
                row["gt" + str(k)] = int((d["labels"][i, k] == j + 1).sum())
            routing.append(row)
            group.append(actions)
        choices.append(group)
    return choices, routing


def run(root, split, out, workers):
    out = Path(out)
    if split == "test":
        from .route import checked_lock

        checked_lock(out)
    d = load(split, root)
    s = load_stats(root, split, d)
    actions, records = io_actions(d, s)
    sensors = out / f"{split}_views.csv"
    write_records(sensors, records)
    rows = evaluate(d, split, actions, workers)
    log = out / f"{split}_branches.csv"
    write_records(log, rows)
    write_json(
        out / f"{split}_bank.json",
        dict(
            split=split,
            rows=len(rows),
            frames=digest(Path(root) / "obs" / f"{split}.npz"),
            features=digest(Path(root) / "stats" / f"{split}.npz"),
            sensors=digest(sensors),
            branches=digest(log),
        ),
    )
    for name in actions[0][0]:
        group = [r for r in rows if r["method"] == name]
        print(name, [sum(r[k] for r in group) for k in ("clean", "placed", "wrong", "disturbed")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--root", default="runs/v3")
    parser.add_argument("--out", default="results/target")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.split, args.out, args.workers)
