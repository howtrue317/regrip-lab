"""Rebuild factorial metrics, lock, guards and pixel counts from the release files."""

import csv
from pathlib import Path

from ..data import digest
from .controller import hold
from .factorial import METHODS, fingerprints, select, summarize
from .factors import DESIGN, EVAL, design, load, views
from .scenes import PARTITIONS, case_at
from .verify import read_json


def check_rows(rows, split, d):
    names = sorted(views(split))
    if len(rows) != len(d["seed"]) * len(names):
        raise ValueError("Missing factorial trials")
    obj = (d["labels"] == 1).sum(axis=(1, 2))
    marker = (d["labels"] == 2).sum(axis=(1, 2))
    for j, r in enumerate(rows):
        i, v = divmod(j, len(names))
        if (
            int(r["seed"]) != d["seed"][i]
            or int(r["pose"]) != d["pose"][i]
            or r["hand"] != d["hand"][i]
            or r["group"] != d["group"][i]
            or r["view"] != names[v]
            or int(r["width"]) != d["width"][i]
            or int(r["obj"]) != obj[i]
            or int(r["marker"]) != marker[i]
        ):
            raise ValueError("Unpaired factorial capture")
        for name, method in METHODS.items():
            k = method.vision
            area, tp, fp = (int(r[k + s]) for s in ("_area", "_tp", "_fp_marker"))
            if not (0 <= tp <= obj[i] and 0 <= fp <= marker[i] and tp + fp <= area <= 4096):
                raise ValueError("Inconsistent object and marker counts")
            if int(r[name + "_ok"]) != (r[name + "_failure"] == "ok"):
                raise ValueError("Placement and reason differ")
            carry = hold(d["trace"][i], method.gate)
            for axis, bound in (("dx", 90), ("dy", 135)):
                val = r[f"{name}_{axis}"]
                if (val == "") != carry or (not carry and not abs(float(val)) <= bound):
                    raise ValueError("Inconsistent carry or correction")


def verify(root, existing=()):
    root = Path(root)
    data = root / "examples/factor"
    result = root / "results/factor"
    lockpath = result / "frozen.json"
    lock = read_json(lockpath)
    chosen = lock["selected"]
    hashes = fingerprints(
        data, root / "examples/variation/mount", root / "examples/weights/residual.npz"
    )
    if (
        lock["weights"] != hashes
        or lock["development_sha256"] != digest(result / "dev.json")
        or lock["methods"] != {k: v.describe() for k, v in METHODS.items()}
    ):
        raise ValueError("Factorial lock mismatch")
    for name in ("binary", "semantic"):
        meta = read_json(data / f"{name}.json")
        if (
            meta["sha256"] != hashes[name]
            or meta["training_sha256"] != digest(data / "train.npz")
            or len(meta["loss"]) != meta["epochs"]
        ):
            raise ValueError("Incorrect training data or checkpoint")
    seen = set(existing)
    for k, spec in PARTITIONS.items():
        seen.update(case_at(k, i)[0].seed for i in range(spec.n))
    total = 0
    for split in ("train", "dev", *EVAL):
        d = load(data, split)
        ids = set(d["seed"])
        if len(ids) != DESIGN[split].n or not seen.isdisjoint(ids):
            raise ValueError("Pose overlap or missing pose")
        seen.update(ids)
        if split == "train":
            continue
        report = read_json(result / f"{split}.json")
        path = result / f"{split}.csv"
        test = split in EVAL
        if (
            report["split"] != split
            or report["records_sha256"] != digest(path)
            or report["sensor_sha256"] != digest(data / f"{split}.npz")
            or report["weights"] != hashes
            or report["lock_sha256"] != (digest(lockpath) if test else None)
            or report["selected"] != (chosen if test else None)
        ):
            raise ValueError("Changed inputs or evaluation rows")
        with path.open(encoding="utf8", newline="") as f:
            records = list(csv.DictReader(f))
        check_rows(records, split, d)
        if (
            report["poses"] != len(ids)
            or report["probes"] != len(list(design(split)))
            or report["views"] != len(records)
            or report["decisions"] != len(records) * len(METHODS)
        ):
            raise ValueError("Inconsistent factorial totals")
        stats = summarize(records, chosen if test else None)
        if any(report[k] != v for k, v in stats.items()):
            raise ValueError("Factorial summaries or matched intervals differ")
        if not test and select(stats["cells"]) != chosen:
            raise ValueError("Selection differs from development")
        if test:
            total += report["decisions"]
    print(f"Verified factorial interventions and control trials for {total:,} held-out decisions.")
    return seen
