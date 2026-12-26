"""Pointing transfer with the four-dataset confidence rule frozen before T-LESS."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..data import digest, write_json
from . import confidence as conf
from . import point, point_rgb, texture
from .retrieval import folds, read_records, write_records


def evaluate(root):
    """Use all frames and the same ten-reference-frame split as the YCB-V study."""
    with ZipFile(texture.archive(root)) as z:
        data, keys, bases, sha = texture.load(root, z)
        rec, visibility = point.annotations(z, bases)
        identities = rec[:, 3]

        @lru_cache(maxsize=16)
        def frame(s, f):
            return point_rgb.rgb(z, bases[s, f], f), data[keys[s, f]].astype(np.float32)

        def mask(k):
            s, f, j, _, _ = rec[k]
            return point_rgb.image(z, f"{bases[s, f]}mask_visib/{f:06d}_{j:06d}.png", True)

        @lru_cache(maxsize=64)
        def reference(k):
            return point.signature(*frame(*rec[k, :2]), mask(k))

        tasks = []
        counts = Counter()
        for s, f, g, a, b, refs in folds(rec, visibility, "ycbv"):
            for target in sorted(set(identities[a])):
                row = dict(scene=s, first=f, second=g, target=target, ref="unavailable")
                tasks.append(row)
                if target not in refs:
                    continue
                k = refs[target]
                row["ref"] = "/".join(map(str, rec[k, :3]))
                for side, fid, group in ((1, f, a), (2, g, b)):
                    rgb, tokens = frame(s, fid)
                    guesses = point.predict(reference(k), rgb, tokens)
                    truth = np.zeros(rgb.shape[:2], bool)
                    for ii in group[identities[group] == target]:
                        truth |= mask(ii) > 0
                    row[f"pixels{side}"] = int(truth.sum())
                    for name, (idx, score, gap) in guesses.items():
                        x, y = point.pixel(idx, *truth.shape)
                        row[f"{name}_p{side}"] = idx
                        row[f"{name}_hit{side}"] = int(truth[y, x])
                        row[f"{name}_score{side}"] = score
                        row[f"{name}_gap{side}"] = gap
                counts[int(s)] += 1
        print("Queries per sequence", sorted(counts.items()), flush=True)
    return tasks, sha


def paired(rows, new, control):
    """Query-weighted paired differences, grouping all prompts and frames per sequence."""
    ids = np.asarray([int(r["scene"]) for r in rows])
    delta = new - control
    groups = np.array([(delta[ids == s].sum(), (ids == s).sum()) for s in np.unique(ids)])
    rng = np.random.default_rng(808953)
    index = rng.integers(len(groups), size=(4000, len(groups)))
    diff, count = groups[index].sum(1).T
    return dict(
        groups=len(groups),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        delta_pp=round(100 * float(delta.mean()), 4),
        ci_pp=np.quantile(100 * diff / count, [0.025, 0.975]).round(4).tolist(),
    )


def summarize(out, locked, sha):
    raw = out / "tless.csv"
    tasks = read_records(raw)
    rows = [r for r in tasks if r["ref"] != "unavailable"]
    params = locked["selected"]
    model = locked["model"]
    x, y = conf.arrays(rows)
    probabilities = conf.predict(model, x)
    decisions = conf.receipt("tless", rows, probabilities, y, params)
    # Audit the vectorized comparison against the lazy callback for every actual request.
    for r, row in zip(rows, decisions, strict=True):
        calls = []

        def get_second():
            calls.append(2)
            return conf.inputs(r, 2)

        got = conf.decide(model, conf.inputs(r, 1), get_second, **params)
        if (
            got[0] != row["frame"]
            or got[1] != row[f"matcher{row['frame']}"]
            or got[2] != int(row["pixel"])
            or got[3] != row[f"p{row['frame']}"]
            or got[4] != len(calls)
            or got[4] != row["read"]
        ):
            raise ValueError("Confidence callback disagrees with the audit")
    p, gold = conf.pick(probabilities, y, params["mode"])
    read, switch = conf.route(p, params["cut"], params["margin"])
    same = np.zeros_like(read)
    same[np.random.default_rng(560015).permutation(len(rows))[: read.sum()]] = True
    random = same & (p[:, 1] > p[:, 0] + params["margin"])
    single = np.zeros_like(read)
    all_views = conf.route(p, 1.01, params["margin"])
    methods = {name: point.statistics(rows, name) for name in point.METHODS}
    first_rule = np.asarray([float(r["hybrid_gap1"]) < 0.05 for r in rows])
    swap = first_rule & np.array(
        [float(r["hybrid_score2"]) > float(r["hybrid_score1"]) for r in rows]
    )
    original_y = y[:, :, 0]
    scores = dict(
        original=conf.stats(original_y, first_rule, swap),
        single=conf.stats(gold, single, single),
        random=conf.stats(gold, same, random),
        always=conf.stats(gold, *all_views),
        active=conf.stats(gold, read, switch),
    )
    result = np.where(switch, gold[:, 1], gold[:, 0])
    old = np.where(swap, original_y[:, 1], original_y[:, 0])
    scene = np.asarray([int(r["scene"]) for r in rows])
    by_scene = {}
    for s in np.unique(scene):
        idx = scene == s
        by_scene[str(s)] = dict(
            single=int(gold[idx, 0].sum()),
            original=conf.stats(original_y[idx], first_rule[idx], swap[idx]),
            active=conf.stats(gold[idx], read[idx], switch[idx]),
        )
    return dict(
        dataset="tless",
        source=texture.SOURCE,
        features=sha,
        sha256=digest(raw),
        lock=digest(out / "confidence.json"),
        selected=params,
        queries=len(tasks),
        no_reference=len(tasks) - len(rows),
        missing_second=sum(int(r["pixels2"]) == 0 for r in rows),
        methods=methods,
        scores=scores,
        diagnostics=conf.reliability(p[:, 0], gold[:, 0]),
        active_minus_original=paired(rows, result, old),
        active_minus_single=paired(rows, result, gold[:, 0]),
        by_scene=by_scene,
    ), decisions


def run(stage, root=Path("runs/v3"), out=Path("results/target/point")):
    lock = out / "confidence.json"
    cfg, cross = conf.freeze(out)
    if stage == "freeze":
        write_records(out / "cross.csv", cross)
        write_json(lock, cfg)
        best = max(
            cfg["grid"], key=lambda r: (r["value"], -sum(s["reads"] for s in r["scores"].values()))
        )
        print("Best cross-fitted development policy", best)
        return
    if cfg != json.loads(lock.read_text()):
        raise ValueError("Pointing confidence model has changed since selection")
    import cv2

    cv2.setNumThreads(1)
    tasks, sha = evaluate(root)
    write_records(out / "tless.csv", tasks)
    stats, rows = summarize(out, cfg, sha)
    write_records(out / "tless_decisions.csv", rows)
    write_json(out / "tless.json", stats)
    print("T-LESS", stats["queries"], "no reference", stats["no_reference"])
    for name, s in stats["scores"].items():
        print(name, s)
    print(stats["active_minus_original"], stats["active_minus_single"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "test"))
    p.add_argument("--root", type=Path, default=Path("runs/v3"))
    p.add_argument("--out", type=Path, default=Path("results/target/point"))
    a = p.parse_args()
    run(a.stage, a.root, a.out)
