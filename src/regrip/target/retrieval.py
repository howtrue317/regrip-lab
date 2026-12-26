"""Visual target retrieval under repeated observations. No cross-frame ID matching."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from ..field.sources import DINO, SOURCES
from .encode import SETS, SOURCES_BOP, VERSION

DESCRIPTORS = ("box_hsv", "hsv", "box_cls", "cls", "patch", "ensemble")
AVAILABLE = ("cls", "patch", "ensemble")
RULES = ("affinity", "margin")
THRESHOLDS = (0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20)
READ_COST = 0.04


def bank(root, key):
    p = Path(root) / "banks" / f"{key}.npz"
    meta = json.loads(p.with_suffix(".json").read_text())
    expected = (key, VERSION, digest(p), SOURCES_BOP[key]["sha256"], SOURCES[DINO]["revision"])
    if tuple(meta[k] for k in ("dataset", "version", "sha256", "archive", "model")) != expected:
        raise ValueError("Incompatible BOP feature bank")
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if str(d["partition"]) != key or str(d["version"]) != VERSION:
        raise ValueError("Wrong feature partition")
    n = meta["regions"]
    for field, shape in dict(
        records=(n, 5), vis=(n,), cls=(n, 2, 384), patches=(n, 384), hsv=(n, 2, 288)
    ).items():
        if d[field].shape != shape or not np.isfinite(d[field]).all():
            raise ValueError("Malformed feature bank")
    return d, meta


def folds(records, vis, dataset):
    """Metadata may build the task and grade a response. Never send it to the matcher."""
    if dataset not in SETS:
        raise ValueError("Unsupported dataset")
    scenes, frames, _, ids, size = records.T
    for scene in np.unique(scenes):
        here = scenes == scene
        fids = np.unique(frames[here])
        reserved = {"lmo": 25, "ycbv": 10, "hope_val": 0, "hb": 10}[dataset]
        ref = ~here if reserved == 0 else here & np.isin(frames, fids[:reserved])
        refs = {}
        for r in np.flatnonzero(ref):
            obj = ids[r]
            if obj not in refs or (vis[r], size[r]) > (vis[refs[obj]], size[refs[obj]]):
                refs[obj] = r
        pool = fids[reserved:]
        n = len(pool) // 2
        for frame, other in zip(pool[:n], pool[n : 2 * n], strict=True):
            a = np.flatnonzero(here & (frames == frame))
            b = np.flatnonzero(here & (frames == other))
            if len(a) < 3:
                continue
            # Avoid constant tie advantages from the annotation order.
            rng = np.random.default_rng([scene, frame, 1731])
            yield scene, frame, other, rng.permutation(a), rng.permutation(b), refs


def rank(scores):
    ix = scores.argmax(axis=0)
    s = scores[ix, np.arange(scores.shape[1])]
    runner = np.partition(scores, -2, axis=0)[-2] if len(scores) > 1 else np.zeros_like(s)
    return ix, s, s - runner


def similarities(x, h, patch):
    """Row zero is a single reference. Remaining rows are anonymous candidates."""
    hist = np.einsum("id,nid->ni", h[0], h[1:])
    cls = np.einsum("id,nid->ni", x[0], x[1:])
    parts = patch[1:] @ patch[0]
    return np.column_stack(
        (
            hist[:, 1],
            hist[:, 0],
            cls[:, 1],
            cls[:, 0],
            parts,
            0.60 * cls[:, 0] + 0.25 * parts + 0.15 * hist[:, 0],
        )
    )


def rows(d, dataset):
    records = d["records"]
    identities = records[:, 3]
    for scene, a, b, ix, iy, refs in folds(records, d["vis"], dataset):
        for obj in sorted(set(identities[ix])):
            q = refs.get(obj)
            row = dict(
                scene=scene,
                first=a,
                second=b,
                target=obj,
                n1=len(ix),
                n2=len(iy),
                present2=int(obj in identities[iy]),
                reference="unavailable",
            )
            if q is None:
                yield row
                continue
            row["reference"] = "/".join(map(str, records[q, :3]))
            row["visible"] = round(float(d["vis"][ix[identities[ix] == obj]].max()), 6)
            for side, ids in enumerate((ix, iy), 1):
                x = np.r_[q, ids]
                scores = similarities(d["cls"][x], d["hsv"][x], d["patches"][x])
                top, s, margin = rank(scores)
                for i, m in enumerate(DESCRIPTORS):
                    r = ids[top[i]]
                    row[f"{m}_id{side}"] = identities[r]
                    row[f"{m}_index{side}"] = records[r, 2]
                    row[f"{m}_score{side}"] = round(float(s[i]), 7)
                    row[f"{m}_gap{side}"] = round(float(margin[i]), 7)
            yield row


def write_records(path, items):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=max(items, key=len).keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def read_records(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def actions(r, m, rule, cut):
    """Query from the first margin only. Apply second evidence after paying the cost."""
    ask = float(r[m + "_gap1"]) < cut
    use = False
    if ask:
        key = m + ("_gap" if rule == "margin" else "_score")
        use = float(r[key + "2"]) > float(r[key + "1"])
    return int(ask), int(use), int(r[m + ("_id2" if use else "_id1")])


def summary(data, m, rule="affinity", cut=0.0):
    valid = [r for r in data if r["reference"] != "unavailable"]
    calls = np.array([actions(r, m, rule, cut) for r in valid])
    gold = np.array([int(r["target"]) for r in valid])
    primary = np.array([int(r[m + "_id1"]) for r in valid]) == gold
    correct = calls[:, 2] == gold
    return dict(
        n=len(valid),
        correct=int(correct.sum()),
        accuracy=float(correct.mean()),
        reads=int(calls[:, 0].sum()),
        swaps=int(calls[:, 1].sum()),
        rescued=int((correct & ~primary).sum()),
        regressed=int((~correct & primary).sum()),
    )


def candidates(data):
    out = []
    for m in AVAILABLE:
        for rule in RULES:
            for cut in THRESHOLDS:
                r = summary(data, m, rule, cut)
                out.append(
                    dict(
                        method=m,
                        rule=rule,
                        cut=cut,
                        **r,
                        utility=round((r["correct"] - READ_COST * r["reads"]) / r["n"], 8),
                    )
                )
    return out


def source_hashes():
    return {
        k: digest(Path(__file__).with_name(k)) for k in ("encode.py", "retrieval.py", "bop.json")
    }


def lock(data, devfile):
    grid = candidates(data)
    win = max(grid, key=lambda r: (r["utility"], r["correct"], -r["reads"]))
    return dict(
        split="lmo",
        read_cost=READ_COST,
        grid=grid,
        selected={k: win[k] for k in ("method", "rule", "cut")},
        source=source_hashes(),
        dev_sha256=digest(devfile),
    )


def summarize(key, path, meta, selected):
    data = read_records(path)
    valid = [r for r in data if r["reference"] != "unavailable"]
    m, rule, cut = selected["method"], selected["rule"], selected["cut"]
    scores = {name: summary(data, name) for name in DESCRIPTORS}
    scores["always"] = summary(data, m, rule, 2.0)
    scores["active"] = summary(data, m, rule, cut)
    strata = {}
    for group, low, high in (("heavy", 0, 0.4), ("partial", 0.4, 0.75), ("clear", 0.75, 1.01)):
        section = [r for r in valid if low <= float(r["visible"]) < high]
        if section:
            strata[group] = dict(single=summary(section, m), active=summary(section, m, rule, cut))
    groups = {}
    for sid in sorted({r["scene"] for r in valid}, key=int):
        section = [r for r in valid if r["scene"] == sid]
        groups[sid] = dict(single=summary(section, m), active=summary(section, m, rule, cut))
    return dict(
        dataset=key,
        meta=meta,
        sha256=digest(path),
        selected=selected,
        scores=scores,
        queries=len(data),
        no_reference=len(data) - len(valid),
        by_visibility=strata,
        missing_second=sum(int(r["present2"]) == 0 for r in valid),
        by_scene=groups,
    )


def run(key, root, out):
    out = Path(out)
    path = out / f"{key}.csv"
    devfile = out / "lmo.csv"
    frozen = out / "frozen.json"
    if key != "lmo":
        choice = json.loads(frozen.read_text())
        if choice != lock(read_records(devfile), devfile):
            raise ValueError("Expected the locked development pilot")
    d, meta = bank(root, key)
    write_records(path, list(rows(d, key)))
    if key == "lmo":
        choice = lock(read_records(path), path)
        write_json(frozen, choice)
    result = summarize(key, path, meta, choice["selected"])
    write_json(path.with_suffix(".json"), result)
    print(key, result["queries"], result["no_reference"], result["selected"])
    for name, s in result["scores"].items():
        print(
            name,
            s["correct"],
            "/",
            s["n"],
            "reads",
            s["reads"],
            "+",
            s["rescued"],
            "-",
            s["regressed"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", choices=SETS, nargs="+")
    parser.add_argument("--root", default="runs/v3")
    parser.add_argument("--out", default="results/target/bop")
    args = parser.parse_args()
    for key in args.sets:
        run(key, args.root, args.out)
