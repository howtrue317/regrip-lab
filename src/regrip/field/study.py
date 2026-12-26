"""Development and held-out scoring are distinct operations joined by a frozen manifest."""

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import save_npz, write_json
from . import images, ur5, ur10
from .metrics import apply_logistic, cutpoint, logistic, metrics, paired
from .sources import UR10, ensure, sha256

BASE = {"ur10": "jaw", "ur5": "end0"}
FIT = {"ur10": logistic, "ur5": ur5.ridge}
PREDICT = {"ur10": apply_logistic, "ur5": ur5.apply_ridge}


@dataclass
class Sample:
    x: dict
    y: np.ndarray
    ids: np.ndarray
    group: np.ndarray
    subsets: dict
    audit: dict
    rejected: list


def audit_bundles(bundles, labels, prior):
    """Track exact decoded RGB reuse. No official label is used to remove any row."""
    seen = {}
    independent = []
    reused = []
    all_keys = set()
    for row, y in zip(bundles, labels, strict=True):
        keys = tuple(row.ravel().tolist())
        repeated = not prior.isdisjoint(keys)
        independent.append(not repeated and keys not in seen)
        reused.append(repeated)
        seen.setdefault(keys, set()).add(int(y))
        all_keys.update(keys)
    audit = dict(
        rgb_arrays=len(all_keys),
        repeated_rgb_arrays=len(prior & all_keys),
        rows_with_prior_frame=sum(reused),
        distinct_bundles=len(seen),
        conflicting_bundles=sum(len(outcomes) > 1 for outcomes in seen.values()),
    )
    return np.asarray(independent), audit


def read(root, task, split):
    if task == "ur10":
        d = ur10.read(root, split)
        return Sample(
            ur10.features(d.signals),
            d.labels,
            d.ids,
            d.ids,
            d.masks(),
            {"excluded": dict(Counter(r["reason"] for r in d.rejected))},
            d.rejected,
        )
    if task != "ur5":
        raise ValueError("Unknown study")
    folder = ensure(root, "ur5-" + split)
    cache = images.cached(root, split)
    x = ur5.features(cache)
    y, group = images.metadata(folder, split)
    prior = set()
    for key in ("train", "val", "test"):
        if key == split:
            break
        prior.update(images.cached(root, key)["keys"].tolist())
    bundles = cache["keys"][cache["ids"]]
    independent, audit = audit_bundles(bundles, y, prior)
    subsets = {"all": np.ones(len(y), bool), "strict": independent}
    return Sample(x, y, np.arange(len(y)), group, subsets, audit, [])


def describe(data):
    return dict(
        n=len(data.ids), failures=int(data.y.sum()), groups=len(set(data.group)), **data.audit
    )


def select(summary, base):
    """Only validation scores are passed in."""

    def ordering(name):
        row = summary[name]["validation"]
        return (-round(row["balanced_accuracy"], 12), -round(row["auroc"], 12), name)

    return min((k for k in summary if k != base), key=ordering)


def evidence(folder, task, split, d, scores):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{task}-{split}.csv"
    subsets = [key for key in d.subsets if key != "all"]
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "group", "failure", *subsets, *scores])
        for i in range(len(d.ids)):
            w.writerow(
                [
                    d.ids[i],
                    d.group[i],
                    d.y[i],
                    *(int(d.subsets[k][i]) for k in subsets),
                    *(repr(float(v[i])) for v in scores.values()),
                ]
            )
    if d.rejected:
        write_json(path.with_suffix(".excluded.json"), d.rejected)
    return sha256(path)


def develop(root, out):
    out = Path(out)
    models = out / "models"
    models.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for task, base in BASE.items():
        train, dev = [read(root, task, s) for s in ("train", "val")]
        rows, scores = {}, {}
        for name, mat in train.x.items():
            weights = FIT[task](mat, train.y)
            path = models / f"{task}-{name}.npz"
            save_npz(path, **weights)
            s = PREDICT[task](weights, dev.x[name])
            cut = cutpoint(dev.y, s)
            scores[name] = s
            rows[name] = dict(
                dimensions=mat.shape[1],
                model_sha256=sha256(path),
                threshold=cut,
                validation=metrics(dev.y, s, cut),
            )
        selected = select(rows, base)
        manifest[task] = dict(
            train=describe(train),
            val=describe(dev),
            baseline=base,
            selected=selected,
            models=rows,
            prediction_sha256=evidence(out / "records", task, "val", dev, scores),
        )
        print(task, "frozen", selected, rows[selected]["validation"])
    write_json(out / "development.json", manifest)
    return manifest


def check_lock(development):
    manifest = json.loads((development / "development.json").read_text(encoding="utf8"))
    for task, base in BASE.items():
        block = manifest[task]
        if block["baseline"] != base or select(block["models"], base) != block["selected"]:
            raise ValueError("Selection no longer matches validation scores")
        for name, row in block["models"].items():
            path = development / "models" / f"{task}-{name}.npz"
            if row["model_sha256"] != sha256(path):
                raise ValueError(f"Frozen head mismatch: {task}/{name}")
        if sha256(development / "records" / f"{task}-val.csv") != block["prediction_sha256"]:
            raise ValueError("Validation records were modified")
    return manifest


def compare(d, scores, block):
    cuts = {k: rec["threshold"] for k, rec in block["models"].items()}
    base, selected = block["baseline"], block["selected"]
    out = {}
    for section, m in d.subsets.items():
        if not m.any():
            out[section] = None
            continue
        calls = {k: v[m] >= cuts[k] for k, v in scores.items()}
        out[section] = dict(
            methods={k: metrics(d.y[m], v[m], cuts[k]) for k, v in scores.items()},
            paired=paired(d.y[m], calls[base], calls[selected], d.group[m]),
        )
    return out


def evaluate(root, development, out):
    development, out = Path(development), Path(out)
    manifest = check_lock(development)
    results = {"lock_sha256": sha256(development / "development.json")}
    for task in BASE:
        block = manifest[task]
        d = read(root, task, "test")
        scores = {}
        if set(d.x) != set(block["models"]):
            raise ValueError("Features and frozen registry differ")
        for name, x in d.x.items():
            path = development / "models" / f"{task}-{name}.npz"
            with np.load(path, allow_pickle=False) as weights:
                scores[name] = PREDICT[task](weights, x)
        results[task] = dict(
            test=describe(d),
            splits=compare(d, scores, block),
            prediction_sha256=evidence(out / "records", task, "test", d, scores),
        )
        for k, v in results[task]["splits"].items():
            if v:
                print(task, k, v["methods"][block["selected"]], v["paired"], flush=True)
    write_json(out / "holdout.json", results)
    return results


def prepare(root, selection, *, test=False, fetch=False, threads=4):
    if selection in ("ur10", "both"):
        ensure(root, UR10, fetch=fetch)
    if selection in ("ur5", "both"):
        for split in ["test"] if test else ["train", "val"]:
            images.prepare(root, split, threads=threads, fetch=fetch)
