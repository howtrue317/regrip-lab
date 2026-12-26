"""Evaluate placement, never pixel overlap alone, on paired simulator checkpoints."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from ..evaluation import BOOTSTRAPS, paired_interval
from .controller import COMPARISON, action, infer, segment
from .lock import TEST, locked, paired_controls
from .scenes import PARTITIONS, TRAINING, BlockCell, case_at, load


def summarize(rows, methods):
    summary = {}
    for view in sorted({r["view"] for r in rows}):
        block = [r for r in rows if r["view"] == view]
        stats = {}
        strata = np.asarray([f"{r['width']}/{r['group']}" for r in block])

        def column(col):
            return np.asarray([int(r[col]) for r in block])

        legacy = column("legacy_ok")
        for name in methods:
            ok = column(name + "_ok")
            union = column(name + "_union")
            inter = column(name + "_inter")

            def per_key(k):
                return {
                    str(v): dict(n=int(idx.sum()), placed=int(ok[idx].sum()))
                    for v in sorted({r[k] for r in block})
                    for idx in [np.array([r[k] == v for r in block])]
                }

            stats[name] = dict(
                n=len(block),
                placed=int(ok.sum()),
                rate=float(ok.mean()),
                failures=dict(
                    Counter(r[name + "_failure"] for r in block if not int(r[name + "_ok"]))
                ),
                retries=int(column(name + "_retry").sum()),
                iou=float(inter.sum() / union.sum()),
                width=per_key("width"),
                group=per_key("group"),
                paint=per_key("paint"),
                paired=paired_interval(strata, ok, legacy),
            )
        summary[view] = stats
    return summary


def score_one(cell, cp, case, trace, rgb, prob, colors, truth, models, methods, cache, row):
    # Two policies with byte-identical actions share one continuation. No tolerance rounding.
    masks = {}
    for name, variant in methods.items():
        if variant.vision not in masks:
            masks[variant.vision] = segment(rgb, prob, colors, variant.vision)
        mask = masks[variant.vision]
        offset = action(models, mask, case.yaw, case.pitch, trace, variant)
        key = None if offset is None else tuple(offset)
        if key not in cache:
            cell.restore(cp)
            cache[key] = cell.execute(offset)
        o = cache[key]
        # Privileged geometry labels enter only the two IoU counters after decision.
        row.update(
            {
                f"{name}_{k}": v
                for k, v in dict(
                    retry=int(offset is not None),
                    dx="" if offset is None else round(float(offset[0]) * 1000, 4),
                    dy="" if offset is None else round(float(offset[1]) * 1000, 4),
                    ok=int(o.success),
                    mm=round(o.distance_mm, 3),
                    failure=o.failure,
                    inter=int((mask & truth).sum()),
                    union=int((mask | truth).sum()),
                ).items()
            }
        )


def evaluate(data, weights, residual, split, out, methods=COMPARISON, *, lock_file=None):
    if split in TRAINING:
        raise ValueError("Training partition cannot be scored")
    if split in TEST:
        if methods != COMPARISON or lock_file is None:
            raise ValueError("A frozen comparison is required")
        weights = locked(weights, residual, lock_file)
    d = load(data, split)
    views = [k for k in ("warm", "repaint") if k in d]
    banks = {v: infer(weights, residual, d[v]) for v in views}
    spec = PARTITIONS[split]
    records = []
    continuations = 0
    for w in spec.widths:
        with BlockCell(w) as cell:
            for i in range(spec.n):
                case, width, paint, _ = case_at(split, i)
                if width != w:
                    continue
                cell.reset(case)
                cp = cell.probe()
                trace = d["trace"][i]
                if not np.allclose(cell.history(), trace, rtol=0, atol=0.001):
                    raise ValueError("Probe did not reproduce under this physics build")
                cache = {}
                for v in views:
                    net, prob, colors = banks[v]
                    row = dict(
                        seed=case.seed,
                        width=w,
                        group=case.group,
                        view=v,
                        paint=paint if v == "repaint" else "warm",
                        gap=round(float(trace[-1, :2].sum()), 3),
                        visible=int(d["mask"][i].sum()),
                    )
                    score_one(
                        cell,
                        cp,
                        case,
                        trace,
                        d[v][i],
                        prob[i],
                        colors[i],
                        d["mask"][i],
                        net,
                        methods,
                        cache,
                        row,
                    )
                    records.append(row)
                continuations += len(cache)
        print(split, w, "mm", len(records), "records", flush=True)
    records.sort(key=lambda r: (r["seed"], r["view"]))
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"{split}.csv"
    with dest.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary = summarize(records, methods)
    for v, stats in summary.items():
        print(split, v, {k: s["placed"] for k, s in stats.items()}, flush=True)
    result = dict(
        split=split,
        scenes=spec.n,
        bootstrap_draws=BOOTSTRAPS,
        branches=continuations,
        decisions=len(records) * len(methods),
        sensor_sha256=digest(Path(data) / f"{split}.npz"),
        mask_sha256=digest(Path(weights) / "visible.npz"),
        residual_sha256=digest(residual),
        records_sha256=digest(dest),
        variants={k: v.describe() for k, v in methods.items()},
        views=summary,
    )
    if split in TEST:
        result["lock_sha256"] = digest(lock_file)
        result["paired_controls"] = paired_controls(records)
    write_json(dest.with_suffix(".json"), result)
    return result
