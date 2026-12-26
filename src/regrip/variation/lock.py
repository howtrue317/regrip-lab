"""Make a fixed choice on development and record all the holdout interventions."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from ..evaluation import paired_interval
from .controller import COMPARISON
from .scenes import PARTITIONS

TEST = ("stress", "regular", "shifted", "compound")
RECIPES = {
    "pilot": ("fit", "pilot"),
    "matrix": ("mount", "matrix"),
    "trial-mount": ("mount", "comparison"),
    "trial-pad": ("pad", "comparison"),
}


def build(weights, results, residual):
    weights, results = Path(weights), Path(results)
    scores = {}
    for name in ("mount", "pad"):
        location = results / f"trial-{name}"
        dev = location / "dev.json"
        d = json.loads(dev.read_text(encoding="utf8"))
        if (
            d["split"] != "dev"
            or d["scenes"] != PARTITIONS["dev"].n
            or d["variants"] != {k: v.describe() for k, v in COMPARISON.items()}
            or d["mask_sha256"] != digest(weights / name / "visible.npz")
            or d["records_sha256"] != digest(location / "dev.csv")
            or d["residual_sha256"] != digest(residual)
        ):
            raise ValueError("Invalid development records")
        scores[name] = dict(
            sha256=digest(dev),
            mask_sha256=d["mask_sha256"],
            **{k: v["recovery"]["placed"] for k, v in d["views"].items()},
        )

    def rank(k):
        w, r = scores[k]["warm"], scores[k]["repaint"]
        return min(w, r), w + r, k == "mount"

    chosen = max(scores, key=rank)
    return dict(
        development=scores,
        selected=chosen,
        policy="recovery",
        mask_sha256=scores[chosen]["mask_sha256"],
        residual_sha256=digest(residual),
        variants={k: v.describe() for k, v in COMPARISON.items()},
        holdouts={k: asdict(PARTITIONS[k]) for k in TEST},
    )


def freeze(weights, results, residual, out):
    lock = build(weights, results, residual)
    write_json(out, lock)
    print("Frozen", lock["selected"], lock["policy"])


def locked(weights, residual, lock_file):
    lock = json.loads(Path(lock_file).read_text(encoding="utf8"))
    if lock["selected"] not in ("mount", "pad"):
        raise ValueError("Unknown training recipe")
    selected = Path(weights) / lock["selected"]
    design = json.loads(json.dumps({k: asdict(PARTITIONS[k]) for k in TEST}))
    if (
        lock["variants"] != {k: v.describe() for k, v in COMPARISON.items()}
        or lock["policy"] != "recovery"
        or lock["holdouts"] != design
        or digest(selected / "visible.npz") != lock["mask_sha256"]
        or digest(residual) != lock["residual_sha256"]
    ):
        raise ValueError("Held-out comparison differs from the frozen protocol")
    return selected


def paired_controls(rows):
    """Compare methods within paint and repaints within policy, never pool both."""
    paired = {}
    blocks = {v: [r for r in rows if r["view"] == v] for v in sorted({r["view"] for r in rows})}

    def compare(a, b, method_a, method_b):
        def keys(block):
            return [(r["seed"], r["group"], r["width"]) for r in block]

        if keys(a) != keys(b):
            raise ValueError("Different physical trials in paired comparison")
        strata = np.asarray([f"{r['width']}/{r['group']}" for r in a])

        def ok(block, method):
            return np.array([int(r[method + "_ok"]) for r in block])

        return paired_interval(strata, ok(a, method_a), ok(b, method_b))

    for key, block in blocks.items():
        paired[key] = {
            k: compare(block, block, "recovery", k) for k in COMPARISON if k != "recovery"
        }
    if "repaint" in blocks:
        paired["repaint_minus_warm"] = {
            k: compare(blocks["repaint"], blocks["warm"], k, k) for k in COMPARISON
        }
    return paired
