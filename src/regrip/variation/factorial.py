"""A new, disjoint paired experiment following the compound failure. No training here."""

import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from ..evaluation import paired_interval
from ..geometry import red_mask
from .controller import COMPARISON, Variant, action
from .factors import DESIGN, EVAL, design, load, trial, views
from .scenes import BlockCell

CANDIDATES = {
    "binary": Variant("binary", "relaxed"),
    "binary_retry": Variant("binary", "relaxed", True),
    "semantic": Variant("semantic", "relaxed"),
    "semantic_retry": Variant("semantic", "relaxed", True),
}
METHODS = {k: COMPARISON[k] for k in ("legacy", "table", "recovery")} | CANDIDATES
REFERENCE = ("legacy", "recovery")
CONDITIONS = ("close", "open")


def read_json(path):
    return Path(path).read_text(encoding="utf8")


def masks(weights, original, rgb):
    """No ground truth, seed, goal or other view enters any image model."""
    from . import masks as first
    from . import semantic

    model, lut = first.read(original)
    return {
        "red": np.stack([red_mask(img) for img in rgb]),
        "table": lut[first.cube(rgb)] > 0.5,
        "cnn": first.probabilities(model, rgb) >= 0.5,
        **{
            h: semantic.probabilities(semantic.read(weights, h), rgb) >= 0.5 for h in semantic.HEADS
        },
    }


def propose(d, split, weights, original, residual):
    from ..learning import configure
    from ..residual import load_residual

    configure(0)
    net = load_residual(residual)
    trials = list(design(split))
    jobs = [[] for _ in trials]
    for view in views(split):
        bank = masks(weights, original, d[view])
        for i, t in enumerate(trials):
            trace = d["trace"][i]
            actions = {}
            for name, method in METHODS.items():
                offset = action(
                    net, bank[method.vision][i], t.case.yaw, t.case.pitch, trace, method
                )
                actions[name] = None if offset is None else tuple(map(float, offset))
            # Simulator IDs are read only after predicting all actions, for retrospective audit.
            truth = d["labels"][i]
            row = dict(
                pose=t.pose,
                seed=t.case.seed,
                hand=t.hand,
                view=view,
                group=t.case.group,
                width=t.width,
                gap=round(float(trace[-1, :2].sum()), 3),
                obj=int((truth == 1).sum()),
                marker=int((truth == 2).sum()),
            )
            for name, batch in bank.items():
                m = batch[i]
                row[name + "_area"] = int(m.sum())
                row[name + "_tp"] = int((m & (truth == 1)).sum())
                row[name + "_fp_marker"] = int((m & (truth == 2)).sum())
            jobs[i].append((row, actions))
        print(split, view, "single-image actions ready", flush=True)
    return [(split, t.pose, t.hand, d["trace"][i], jobs[i]) for i, t in enumerate(trials)]


def rollout(block):
    """Each unique continuation is integrated once. No rounding in action comparison."""
    w = block[0][-1][0][0]["width"]
    rows = []
    branches = 0
    with BlockCell(w) as cell:
        for split, i, hand, trace, work in block:
            t = trial(split, i, hand)
            if t.width != w:
                raise ValueError("Incompatible scene width")
            cell.reset(t.case)
            cp = cell.probe()
            if not np.allclose(trace, cell.history(), atol=0.001, rtol=0):
                raise ValueError("Changed pre-decision physics")
            cache = {}
            for row, actions in work:
                for name, a in actions.items():
                    if a not in cache:
                        cell.restore(cp)
                        cache[a] = cell.execute(a)
                    o = cache[a]
                    row[name + "_dx"] = "" if a is None else round(a[0] * 1000, 4)
                    row[name + "_dy"] = "" if a is None else round(a[1] * 1000, 4)
                    row[name + "_ok"] = int(o.success)
                    row[name + "_mm"] = round(o.distance_mm, 3)
                    row[name + "_failure"] = o.failure
                rows.append(row)
            branches += len(cache)
    return rows, branches


def placement(block, method):
    return np.array([int(r[method + "_ok"]) for r in block])


def paired(a, b, first, other):
    def keys(rows):
        return [(r["seed"], r["group"], r["width"]) for r in rows]

    if keys(a) != keys(b):
        raise ValueError("Unpaired scene keys")
    strata = np.array([f"{r['group']}/{r['width']}" for r in a])
    return paired_interval(strata, placement(a, first), placement(b, other))


def describe(block, name):
    vision = METHODS[name].vision

    def total(key):
        return sum(int(r[key]) for r in block)

    hits = total(vision + "_tp")
    union = total("obj") + total(vision + "_area") - hits
    return dict(
        placed=total(name + "_ok"),
        n=len(block),
        retries=sum(r[name + "_dx"] != "" for r in block),
        iou=hits / union,
        marker_pixels=total("marker"),
        marker_fp=total(vision + "_fp_marker"),
    )


def summarize(rows, selected=None):
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["hand"] + "/" + r["view"]].append(r)
    cells = {}
    for key, block in sorted(blocks.items()):
        cells[key] = dict(methods={k: describe(block, k) for k in METHODS})
        if selected:
            cells[key]["paired"] = {
                k: paired(block, block, selected, k) for k in METHODS if k != selected
            }
    report = {"cells": cells}
    if len(blocks) > 1:
        # Marker recolor effect within a physical checkpoint and a fixed object paint.
        report["marker_effect"] = {
            k: {m: paired(blocks[k + "_marker"], block, m, m) for m in METHODS}
            for k, block in list(blocks.items())
            if not k.endswith("_marker")
        }
        # Preserve all outcomes for a pose across both commands and both repaints.
        unit = next(iter(blocks.values()))
        if len(blocks) != 8 or any(
            [r["seed"] for r in b] != [r["seed"] for r in unit] for b in blocks.values()
        ):
            raise ValueError("Incomplete factorial series")
        strata = np.array([f"{r['group']}/{r['width']}" for r in unit])
        means = {k: np.mean([placement(b, k) for b in blocks.values()], axis=0) for k in METHODS}
        report["pose_average"] = {k: float(v.mean()) for k, v in means.items()}
        if selected:
            report["pose_paired"] = {
                k: paired_interval(strata, means[selected], v)
                for k, v in means.items()
                if k != selected
            }
    return report


def select(cells):
    def score(k):
        values = [b["methods"][k]["placed"] for b in cells.values()]
        return min(values), sum(values), k.startswith("binary"), not k.endswith("_retry")

    return max(CANDIDATES, key=score)


def fingerprints(weights, original, residual):
    paths = {k: Path(weights) / f"{k}.npz" for k in ("binary", "semantic")}
    paths.update(previous=Path(original) / "visible.npz", residual=Path(residual))
    return {k: digest(p) for k, p in paths.items()}


def freeze(dev, out):
    dev = Path(dev)
    d = json.loads(read_json(dev))
    if d["split"] != "dev" or digest(dev.with_suffix(".csv")) != d["records_sha256"]:
        raise ValueError("Only intact development records may determine the winner")
    key = select(d["cells"])
    lock = dict(
        development_sha256=digest(dev),
        selected=key,
        weights=d["weights"],
        methods={k: v.describe() for k, v in METHODS.items()},
    )
    write_json(out, lock)
    print("Factorial policy locked:", key)
    return lock


def evaluate(data, weights, original, residual, split, out, workers=1, lock_file=None):
    if split not in ("dev", *EVAL) or not 1 <= workers <= 16:
        raise ValueError("Use dev or a held-out split and 1–16 workers")
    hashes = fingerprints(weights, original, residual)
    chosen = None
    if split in EVAL:
        if not lock_file:
            raise ValueError("Freeze the development decision first")
        lock = json.loads(read_json(lock_file))
        chosen = lock["selected"]
        if (
            lock["weights"] != hashes
            or chosen not in CANDIDATES
            or lock["methods"] != {k: v.describe() for k, v in METHODS.items()}
        ):
            raise ValueError("The frozen setup changed")
    d = load(data, split)
    work = propose(d, split, weights, original, residual)
    chunks = []
    for width in DESIGN[split].widths:
        part = [job for job, w in zip(work, d["width"], strict=True) if w == width]
        chunks.extend([part[i : i + 48] for i in range(0, len(part), 48)])
    rows = []
    branches = 0
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        rollouts = pool.map(rollout, chunks) if pool else map(rollout, chunks)
        for j, (records, count) in enumerate(rollouts):
            rows.extend(records)
            branches += count
            if j % 4 == 0:
                print(split, len(rows), "observations", branches, "branches", flush=True)
    finally:
        if pool:
            pool.shutdown()
    rows.sort(key=lambda r: (r["pose"], r["hand"], r["view"]))
    path = Path(out) / f"{split}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    stats = summarize(rows, chosen)
    report = dict(
        split=split,
        poses=DESIGN[split].n,
        probes=len(work),
        views=len(rows),
        decisions=len(rows) * len(METHODS),
        branches=branches,
        weights=hashes,
        lock_sha256=digest(lock_file) if chosen else None,
        selected=chosen,
        sensor_sha256=digest(Path(data) / f"{split}.npz"),
        records_sha256=digest(path),
        **stats,
    )
    write_json(path.with_suffix(".json"), report)
    for k, b in stats["cells"].items():
        print(k, [v["placed"] for v in b["methods"].values()], flush=True)
    return report
