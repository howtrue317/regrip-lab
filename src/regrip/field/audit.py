"""Post-hoc diagnostics. Read frozen scores and group metadata, never fit a head."""

import csv
import json
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from . import images
from .sources import UR10, ensure


def ranking(y, score, group):
    """Decompose pooled AUROC into same-group and cross-group failure/success pairs."""
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    diff = score[pos, None] - score[None, neg]
    within = group[pos, None] == group[None, neg]
    correct = (diff > 0) + 0.5 * (diff == 0)

    def stats(mask):
        return dict(
            pairs=int(mask.sum()), auroc=float(correct[mask].mean()) if mask.any() else None
        )

    return dict(within=stats(within), across=stats(~within))


def terminal(root):
    """The intervention column is only opened here, after the frozen test."""
    import pyarrow.parquet as pq

    folder = ensure(root, UR10)
    table = pq.read_table(
        [str(folder / f"file-{n:03d}.parquet") for n in range(5)],
        columns=["episode_index", "intervention", "next.done", "next.success"],
    )
    end = table["next.done"].to_numpy().ravel() == 1
    ids = table["episode_index"].to_numpy()[end]
    flag = table["intervention"].to_numpy().ravel()[end].astype(bool)
    fail = 1 - table["next.success"].to_numpy().ravel()[end].astype(int)
    if not np.array_equal(np.sort(ids), np.arange(1393)):
        raise ValueError("Expected a terminal row for each UR10 episode")
    subsets = {
        "training": (0, 500),
        "validation": (500, 710),
        "recovery": (710, 994),
        "tail": (994, 1393),
    }
    out = {}
    for key, (lo, hi) in subsets.items():
        m = (ids >= lo) & (ids < hi)
        out[key] = dict(
            n=int(m.sum()),
            intervention=int(flag[m].sum()),
            failures=int(fail[m].sum()),
            failures_with_intervention=int(fail[m & flag].sum()),
        )
    return out


def conflict_counts(keys, y):
    """How many errors are unavoidable for any deterministic RGB-only labeler here?"""
    counts = {}
    for row, label in zip(keys, y, strict=True):
        counts.setdefault(tuple(row.ravel().tolist()), [0, 0])[int(label)] += 1
    lower = sum(min(pair) for pair in counts.values())
    return dict(
        n=len(y),
        distinct=len(counts),
        conflicting=sum(min(a) > 0 for a in counts.values()),
        minimum_errors=lower,
        observed_accuracy_ceiling=1 - lower / len(y),
    )


def audit(root, study, development=None):
    study = Path(study)
    dev = Path(development or study) / "development.json"
    lock = json.loads(dev.read_text(encoding="utf8"))
    result = study / "holdout.json"
    test = json.loads(result.read_text(encoding="utf8"))
    if digest(dev) != test["lock_sha256"]:
        raise ValueError("Holdout provenance differs")
    report = {"holdout_sha256": digest(result)}
    for task, config in lock.items():
        path = study / "records" / f"{task}-test.csv"
        if digest(path) != test[task]["prediction_sha256"]:
            raise ValueError("Scores differ from the frozen holdout")
        with path.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        y = np.array([int(r["failure"]) for r in rows])
        group = np.array([r["recovery" if task == "ur10" else "group"] for r in rows])
        block = {"groups": len(np.unique(group)), "ranking": {}}
        for k in [config["baseline"], config["selected"]]:
            score = np.asarray([float(r[k]) for r in rows])
            block["ranking"][k] = ranking(y, score, group)
        if task == "ur10":
            block["terminal"] = terminal(root)
        else:
            cache = images.cached(root, "test")
            block["ambiguity"] = conflict_counts(cache["keys"][cache["ids"]], y)
        report[task] = block
    write_json(study / "audit.json", report)
    return report
