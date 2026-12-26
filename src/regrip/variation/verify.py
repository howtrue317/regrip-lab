"""Cross-check compressed sensor files, scores, protected splits and all contrasts."""

import csv
import json
from pathlib import Path

import numpy as np

from ..data import digest
from .controller import COMPARISON, DEVELOPMENT, PILOT, hold
from .evaluate import summarize
from .lock import RECIPES, TEST, build, locked, paired_controls
from .scenes import PARTITIONS, TRAINING, load


def read_json(p):
    return json.loads(p.read_text(encoding="utf8"))


def check_table(path, data, methods, residual, weights, captures, split, lock_file=None):
    spec = PARTITIONS[split]
    report = read_json(path.with_suffix(".json"))
    if (
        report["split"] != split
        or report["scenes"] != spec.n
        or report["records_sha256"] != digest(path)
        or report["sensor_sha256"] != digest(captures / f"{split}.npz")
        or report["residual_sha256"] != digest(residual)
        or report["mask_sha256"] != digest(weights / "visible.npz")
        or report["variants"] != {k: v.describe() for k, v in methods.items()}
    ):
        raise ValueError(f"Broken report chain: {path.name}")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    views = sorted(k for k in ("warm", "repaint") if k in data)
    if len(rows) != spec.n * len(views) or report["decisions"] != len(rows) * len(methods):
        raise ValueError("Missing records")
    for j, r in enumerate(rows):
        i, v = divmod(j, len(views))
        obs = data["trace"][i]
        if (
            int(r["seed"]) != data["seed"][i]
            or int(r["width"]) != data["width"][i]
            or r["group"] != data["group"][i]
            or r["view"] != views[v]
            or r["paint"] != (data["color"][i] if views[v] == "repaint" else "warm")
            or int(r["visible"]) != data["mask"][i].sum()
            or abs(float(r["gap"]) - obs[-1, :2].sum()) > 0.00051
        ):
            raise ValueError("Unmatched decision, paint, width or trace")
        for name, model in methods.items():
            k = name + "_"
            retry = not hold(obs, model.gate)
            if (
                int(r[k + "retry"]) != retry
                or int(r[k + "ok"]) != (r[k + "failure"] == "ok")
                or not 0 <= int(r[k + "inter"]) <= int(r["visible"]) <= int(r[k + "union"]) <= 4096
                or not 0 <= float(r[k + "mm"]) < 1e5
            ):
                raise ValueError("Bad outcome or hold gate")
            for axis, maximum in (("dx", 90), ("dy", 135)):
                value = r[k + axis]
                if (retry and (not value or not abs(float(value)) <= maximum)) or (
                    not retry and value
                ):
                    raise ValueError("Bad XY workspace constraint")
    if summarize(rows, methods) != report["views"]:
        raise ValueError("Scene summaries differ")
    if lock_file is not None:
        if report["lock_sha256"] != digest(lock_file) or report[
            "paired_controls"
        ] != paired_controls(rows):
            raise ValueError("Frozen ablations differ")
    return report["decisions"]


def verify(root, existing_ids=()):
    root = Path(root)
    captures = root / "examples/variation"
    residual = root / "examples/weights/residual.npz"
    results = root / "results/variation"
    seen = set(existing_ids)
    base = load(captures, "fit")
    for key in TRAINING:
        d = load(captures, key)
        for field in ("seed", "trace", "width", "group", "color"):
            if not np.array_equal(d[field], base[field]):
                raise ValueError("Camera comparison changed training states")
        folder = captures / ("pilot" if key == "fit" else key)
        meta = read_json(folder / "visible.json")
        if (
            meta["training_sha256"] != digest(captures / f"{key}.npz")
            or meta["sha256"] != digest(folder / "visible.npz")
            or len(meta["loss"]) != meta["epochs"]
        ):
            raise ValueError("Unverified segmentation weights")

    def distinct(d):
        ids = set(d["seed"])
        if len(ids) != len(d["seed"]) or not seen.isdisjoint(ids):
            raise ValueError("Training and evaluation scenes overlap")
        seen.update(ids)

    distinct(base)
    dev = load(captures, "dev")
    distinct(dev)
    for recipe, (train, ablation) in RECIPES.items():
        models = captures / ("pilot" if train == "fit" else train)
        methods = {"pilot": PILOT, "matrix": DEVELOPMENT, "comparison": COMPARISON}[ablation]
        check_table(results / recipe / "dev.csv", dev, methods, residual, models, captures, "dev")
    lock_file = results / "frozen.json"
    if read_json(lock_file) != json.loads(json.dumps(build(captures, results, residual))):
        raise ValueError("Reconstructed development choice differs")
    chosen = locked(captures, residual, lock_file)
    count = 0
    for split in TEST:
        d = load(captures, split)
        distinct(d)
        count += check_table(
            results / f"{split}.csv", d, COMPARISON, residual, chosen, captures, split, lock_file
        )
    print(
        f"Verified {sum(PARTITIONS[k].n for k in TEST):,} fresh test states and "
        f"{count:,} method × view decisions with paired intervals."
    )
