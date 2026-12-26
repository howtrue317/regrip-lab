"""Offline consistency checks for the aggregate public study. No raw samples required."""

import json
from pathlib import Path

import numpy as np

from ..data import digest
from .study import BASE, select


def check_metrics(m):
    tp, fp, tn, fn = [m[k] for k in ("tp", "fp", "tn", "fn")]
    if min(tp, fp, tn, fn) < 0 or m["n"] != tp + fp + tn + fn or m["failures"] != tp + fn:
        raise ValueError("Bad confusion counts")
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    if not (
        np.allclose(
            [recall, specificity, 0.5 * (recall + specificity)],
            [m["recall"], m["specificity"], m["balanced_accuracy"]],
            atol=1e-12,
            rtol=0,
        )
        and 0 <= m["auroc"] <= 1
    ):
        raise ValueError("Inconsistent binary metrics")


def verify(folder):
    folder = Path(folder)
    paths = [folder / f"{k}.json" for k in ("development", "holdout", "audit")]
    dev, test, audit = [json.loads(p.read_text(encoding="utf8")) for p in paths]
    if test["lock_sha256"] != digest(paths[0]) or audit["holdout_sha256"] != digest(paths[1]):
        raise ValueError("Field lock mismatch")
    for k, base in BASE.items():
        model, block = dev[k], test[k]
        selected = model["selected"]
        if model["baseline"] != base or select(model["models"], base) != selected:
            raise ValueError("Wrong development selection")
        for record in model["models"].values():
            check_metrics(record["validation"])
            if record["validation"]["n"] != model["val"]["n"]:
                raise ValueError("Validation count mismatch")
        for scores in block["splits"].values():
            methods = scores["methods"]
            if set(methods) != set(model["models"]):
                raise ValueError("Missing frozen ablation")
            for m in methods.values():
                check_metrics(m)
            a, b = methods[selected], methods[base]
            p = scores["paired"]
            if (
                abs(a["balanced_accuracy"] - b["balanced_accuracy"] - p["delta"]) > 1e-12
                or a["tp"] + a["tn"] - b["tp"] - b["tn"] != p["corrected"] - p["regressed"]
                or not (0 < p["valid_draws"] <= p["draws"] and -1 <= p["low"] <= p["high"] <= 1)
            ):
                raise ValueError("Paired scores disagree")
        for name, groups in audit[k]["ranking"].items():
            m = block["splits"]["all"]["methods"][name]
            pairs = sum(g["pairs"] for g in groups.values())
            numerator = sum(g["pairs"] * g["auroc"] for g in groups.values())
            if (
                pairs != m["failures"] * (m["n"] - m["failures"])
                or abs(numerator / pairs - m["auroc"]) > 1e-12
            ):
                raise ValueError("Cohort ranking decomposition failed")
    for part in ("recovery", "tail"):
        b = test["ur10"]["splits"][part]["methods"]["jaw"]
        counts = audit["ur10"]["terminal"][part]
        if any(counts[k] != b[k] for k in ("n", "failures")):
            raise ValueError("UR10 cohort mismatch")
    if audit["ur5"]["ambiguity"]["conflicting"] != test["ur5"]["test"]["conflicting_bundles"]:
        raise ValueError("UR5 frame reuse mismatch")
    print("Verified both external study summaries, frozen selections and cohort decompositions.")
