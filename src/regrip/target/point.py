"""Reference-guided point localization with full query frames, without query proposals."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..data import digest, write_json
from . import point_rgb
from .encode import SETS, archive, normalize
from .point_rgb import H, W
from .retrieval import READ_COST, folds, read_records, write_records

METHODS = ("copy", "hsv", "prototype", "contrast", "mix", "local", "reject", "hybrid")
CUTS = (0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.15)
V, U = np.mgrid[:H, :W]


def grid_mask(mask):
    import cv2

    return cv2.resize((mask > 0).astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)


def signature(rgb, tokens, mask):
    """One reference RGB view and one annotated positive instance."""
    import cv2

    area = grid_mask(mask)
    row, col = np.nonzero(mask)
    h, w = mask.shape
    dist = ((U + 0.5) / W - col.mean() / w) ** 2 + ((V + 0.5) / H - row.mean() / h) ** 2
    prior = int(np.argmin(dist))
    positive = normalize((area[..., None] * tokens).sum((0, 1)))
    background = normalize(((1.0 - area[..., None]) * tokens).sum((0, 1)))
    hist = cv2.calcHist(
        [cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)],
        [0, 1, 2],
        mask,
        [18, 4, 4],
        [0, 180, 0, 256, 0, 256],
    )
    hist = 2 * hist + np.roll(hist, -1, axis=0) + np.roll(hist, 1, axis=0)
    hist = np.sqrt(hist / max(float(hist.max()), 1))
    # Keep positive patches and hard background lookalikes from the reference.
    pos = tokens[area >= min(0.5, float(area.max()))]
    neg = tokens[area == 0]
    if len(neg) == 0:
        raise ValueError("No background available in reference")
    close = np.argsort(neg @ positive, kind="stable")[-64:]
    uniform = np.linspace(0, len(neg) - 1, min(64, len(neg)), dtype=int)
    neg = neg[np.unique(np.r_[close, uniform])]
    return prior, positive, normalize(positive - background * 0.5), hist, pos, neg


def peak(values):
    """Confidence gap outside a two-patch neighborhood of the selected pixel."""
    idx = int(values.argmax())
    v, u = divmod(idx, W)
    distant = (V - v) ** 2 + (U - u) ** 2 > 4
    score = float(values[v, u])
    return idx, round(score, 7), round(score - float(values[distant].max()), 7)


def predict(reference, rgb, tokens):
    """No query annotation, candidate center, object ID or prior score as input."""
    import cv2

    prior, pos, contrast, hist, positive, negative = reference
    color = cv2.calcBackProject(
        [cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)], [0, 1, 2], hist, [0, 180, 0, 256, 0, 256], 255
    )
    hue = cv2.resize(color.astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_AREA)
    proto = tokens @ pos
    centered = tokens @ contrast
    x = tokens.reshape(-1, tokens.shape[-1])
    local = (x @ positive.T).max(1).reshape(H, W)
    reject = local - 0.8 * (x @ negative.T).max(1).reshape(H, W)
    maps = (
        hue,
        proto,
        centered,
        0.8 * centered + 0.2 * hue,
        local,
        reject,
        0.45 * reject + 0.40 * centered + 0.15 * hue,
    )
    out = {"copy": (prior, 0.0, 0.0)}
    for name, m in zip(METHODS[1:], maps, strict=True):
        smooth = cv2.GaussianBlur(m, (3, 3), 0.65)
        out[name] = peak(0.65 * m + 0.35 * smooth)
    return out


def pixel(index, height, width):
    y, x = divmod(index, W)
    return int((x + 0.5) * width / W), int((y + 0.5) * height / H)


def annotations(z, bases):
    records, visible = [], []
    for s in sorted({k[0] for k in bases}):
        base = next(b for k, b in bases.items() if k[0] == s)
        gt = json.loads(z.read(base + "scene_gt.json"))
        info = json.loads(z.read(base + "scene_gt_info.json"))
        for seq, f in bases:
            if seq != s:
                continue
            for j, (obj, label) in enumerate(zip(gt[str(f)], info[str(f)], strict=True)):
                n = label["px_count_visib"]
                if n < 100:
                    continue
                records.append((seq, f, j, obj["obj_id"], n))
                visible.append(label["visib_fract"])
    return np.array(records), np.array(visible)


def evaluate(z, key, root):
    """Build references, ask for a pixel, then consult query masks only to grade it."""
    data, keys, sha = point_rgb.load(key, root, z)
    bases = dict(point_rgb.frames(z, key))
    records, vis = annotations(z, bases)

    @lru_cache(maxsize=8)
    def frame(s, f):
        return point_rgb.rgb(z, bases[s, f], f), data[keys[s, f]].astype(np.float32)

    def mask(k):
        s, f, j, _, _ = records[k]
        return point_rgb.image(z, f"{bases[s, f]}mask_visib/{f:06d}_{j:06d}.png", True)

    @lru_cache(maxsize=80)
    def reference(k):
        s, f = records[k, :2]
        return signature(*frame(s, f), mask(k))

    items = []
    for s, f, g, a, b, refs in folds(records, vis, key):
        obj = records[:, 3]
        for target in sorted(set(obj[a])):
            if target not in refs:
                raise ValueError("Missing eligible reference")
            ref = refs[target]
            record = dict(
                scene=s, first=f, second=g, target=target, ref="/".join(map(str, records[ref, :3]))
            )
            for side, fid, group in ((1, f, a), (2, g, b)):
                rgb, tokens = frame(s, fid)
                predictions = predict(reference(ref), rgb, tokens)
                truth = np.zeros(rgb.shape[:2], bool)
                for k in group[obj[group] == target]:
                    truth |= mask(k) > 0
                record[f"pixels{side}"] = int(truth.sum())
                for m, (idx, score, gap) in predictions.items():
                    x, y = pixel(idx, *truth.shape)
                    record[f"{m}_p{side}"] = idx
                    record[f"{m}_hit{side}"] = int(truth[y, x])
                    record[f"{m}_score{side}"] = score
                    record[f"{m}_gap{side}"] = gap
            items.append(record)
    return items, sha


def statistics(rows, method, cut=0.0):
    hits = reads = changed = wins = losses = 0
    for r in rows:
        first = int(r[method + "_hit1"])
        request = float(r[method + "_gap1"]) < cut
        switch = request and float(r[method + "_score2"]) > float(r[method + "_score1"])
        hit = int(r[method + "_hit2"]) if switch else first
        hits += hit
        reads += request
        changed += switch
        wins += hit > first
        losses += hit < first
    return dict(hits=hits, n=len(rows), reads=reads, changed=changed, wins=wins, losses=losses)


def lock(out):
    path = out / "lmo.csv"
    dev = read_records(path)
    grid = []
    for m in METHODS[1:]:
        for c in CUTS:
            s = statistics(dev, m, c)
            grid.append(
                dict(method=m, cut=c, **s, utility=round(s["hits"] - READ_COST * s["reads"], 4))
            )
    win = max(grid, key=lambda r: (r["utility"], -r["reads"]))
    return dict(
        dev=digest(path),
        source=digest(__file__),
        tokens=digest(point_rgb.__file__),
        selected={k: win[k] for k in ("method", "cut")},
        grid=grid,
    )


def summarize(key, path, frozen, features):
    rows = read_records(path)
    method = frozen["selected"]["method"]
    scores = {k: statistics(rows, k) for k in METHODS}
    scores["always"] = statistics(rows, method, 10.0)
    scores["active"] = statistics(rows, **frozen["selected"])
    scenes = defaultdict(list)
    for r in rows:
        scenes[r["scene"]].append(r)
    per_scene = {
        i: dict(single=statistics(items, method), active=statistics(items, **frozen["selected"]))
        for i, items in scenes.items()
    }
    return dict(
        dataset=key,
        features=features,
        sha256=digest(path),
        selected=frozen["selected"],
        scores=scores,
        by_scene=per_scene,
    )


def run(key, root, out):
    import cv2

    cv2.setNumThreads(1)
    file = out / f"{key}.csv"
    if key != "lmo" and lock(out) != json.loads((out / "frozen.json").read_text()):
        raise ValueError("Pointing pilot changed before transfer")
    with ZipFile(archive(root, key)) as z:
        items, features = evaluate(z, key, root)
    write_records(file, items)
    frozen = lock(out)
    if key == "lmo":
        write_json(out / "frozen.json", frozen)
    result = summarize(key, file, frozen, features)
    write_json(file.with_suffix(".json"), result)
    print(key, "queries", len(items), frozen["selected"])
    for k, r in result["scores"].items():
        print(k, r["hits"], "reads", r["reads"], "+", r["wins"], "-", r["losses"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets", nargs="+", choices=SETS)
    p.add_argument("--root", default="runs/v3")
    p.add_argument("--out", default="results/target/point")
    args = p.parse_args()
    for k in args.sets:
        run(k, args.root, Path(args.out))
