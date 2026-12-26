"""Build a static, auditable browser for every held-out factorial observation."""

import base64
import csv
import io
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import digest, write_json
from . import factors
from .verify import read_json

FIELDS = (
    "seed",
    "width",
    "group",
    "recovery_ok",
    "semantic_ok",
    "recovery_mm",
    "semantic_mm",
    "recovery_dx",
    "recovery_dy",
    "semantic_dx",
    "semantic_dy",
    "cnn_area",
    "semantic_area",
    "marker",
    "cnn_fp_marker",
    "semantic_fp_marker",
    "obj",
    "semantic_failure",
)
COLS = 10
BASE = np.array([15, 30, 43], np.uint8)
MINT = np.array([92, 225, 200], np.uint8)
ORANGE = np.array([255, 173, 85], np.uint8)
BLUE = np.array([142, 151, 252], np.uint8)


def subset(rows, hand, view):
    return [r for r in rows if r["hand"] == hand and r["view"] == view]


def shade(d, indices, bank, items):
    """Display predicted foreground and marker contamination as separate colors."""
    labels = d["labels"][indices]
    object_id = labels == 1
    marker = labels == 2
    panels = []
    for name, pred in bank.items():
        expected = [(int(r[name + "_area"]), int(r[name + "_fp_marker"])) for r in items]
        actual = np.column_stack((pred.sum((1, 2)), (pred & marker).sum((1, 2))))
        if not np.array_equal(expected, actual):
            raise ValueError(f"Mask counts do not match the locked run: {name}")
        panel = np.where(pred[..., None], MINT, BASE)
        panel[marker & pred] = ORANGE
        panels.append(panel)
    gt = np.where(object_id[..., None], MINT, BASE)
    gt[marker] = BLUE
    return [*panels, gt]


def atlas(root, folder, rows):
    from ..learning import configure
    from . import masks, semantic

    configure(0)
    root = Path(root)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    d = factors.load(root / "examples/factor", "factor")
    first, _ = masks.read(root / "examples/variation/mount")
    best = semantic.read(root / "examples/factor", "semantic")
    manifest = {}
    for hand in ("close", "open"):
        indices = np.flatnonzero(d["hand"] == hand)
        for view in factors.VIEWS:
            items = subset(rows, hand, view)
            rgb = d[view][indices]
            if [int(r["seed"]) for r in items] != d["seed"][indices].tolist():
                raise ValueError("Mismatched camera rows")
            masks_by_model = {
                "cnn": masks.probabilities(first, rgb) >= 0.5,
                "semantic": semantic.probabilities(best, rgb) >= 0.5,
            }
            panels = shade(d, indices, masks_by_model, items)
            joined = np.concatenate([rgb, *panels], axis=2)
            tiles = joined.reshape(-1, COLS, 64, 4 * 64, 3).transpose(0, 2, 1, 3, 4)
            path = folder / f"{hand}-{view}.png"
            Image.fromarray(tiles.reshape(-1, COLS * 4 * 64, 3)).save(path, compress_level=8)
            manifest[path.name] = digest(path)
            print(hand, view, path.stat().st_size, "bytes", flush=True)
    write_json(folder / "atlas.json", manifest)


def compact(r):
    def value(k):
        v = r[k]
        if v == "":
            return None
        if k in ("group", "semantic_failure"):
            return v
        return float(v) if "." in v else int(v)

    return [value(k) for k in FIELDS]


def read_rows(root):
    path = Path(root) / "results/factor/factor.csv"
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def requested_views(root):
    from .second import load

    sensors = load(root / "examples/second", "test")

    def frame(im):
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    records = []
    with (root / "results/second/test.csv").open(encoding="utf8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if not int(row["sparse7_request"]):
                continue
            if int(row["seed"]) != sensors["seed"][i]:
                raise ValueError("Unmatched opposite-view examples")
            info = {
                k: int(row[k])
                for k in (
                    "seed",
                    "width",
                    "primary",
                    "opposite",
                    "single_ok",
                    "sparse7_ok",
                    "sparse7_replace",
                )
            }
            info.update(front=frame(sensors["primary"][i]), back=frame(sensors["opposite"][i]))
            records.append(info)
    return sorted(records, key=lambda r: (r["single_ok"] - r["sparse7_ok"], r["seed"]))


def payload(root, folder):
    root = Path(root)
    res = root / "results"
    rows = read_rows(root)
    gallery = {}
    for stem, selector in read_json(res / "factor/gallery.json").items():
        data = read_json(folder / f"{stem}.json")
        if any(data[k] != v for k, v in selector.items() if k not in ("first", "second")):
            raise ValueError("Movie metadata differs")
        for ext, sha in data["artifacts"].items():
            if sha != digest(folder / (stem + ext)):
                raise ValueError("Bad media receipt")
        gallery[stem] = data
    for name, sha in read_json(folder / "atlas.json").items():
        if digest(folder / name) != sha:
            raise ValueError("Bad sensor sheet")
    field = {}
    for name in ("ur5", "ur10"):
        dev = read_json(res / "field/development.json")[name]
        test = read_json(res / "field/holdout.json")[name]
        base, pick = dev["baseline"], dev["selected"]

        def scores(stats, a=base, b=pick):
            return [stats[k]["balanced_accuracy"] for k in (a, b)]

        field[name] = dict(
            n=test["test"]["n"],
            val=scores({k: v["validation"] for k, v in dev["models"].items()}),
            **{k: scores(v["methods"]) for k, v in test["splits"].items()},
        )
    table = read_json(res / "factor/factor.json")
    return dict(
        fields=FIELDS,
        cols=COLS,
        clips=gallery,
        field=field,
        factor=table,
        clean={
            k: read_json(res / f"factor/{k}.json")["cells"]["stock/warm"]["methods"]
            for k in ("regular", "shifted")
        },
        extra=read_json(res / "second/test.json"),
        requested=requested_views(root),
        rows={key: [compact(r) for r in subset(rows, *key.split("/"))] for key in table["cells"]},
    )


def build(root, *, render=False):
    root = Path(root)
    folder = root / "docs/media/factors"
    if render:
        atlas(root, folder, read_rows(root))
    template = files("regrip").joinpath("experiments.html").read_text(encoding="utf8")
    data = json.dumps(
        payload(root, folder), separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    body = template.replace("@@PAYLOAD@@", data.replace("<", "\\u003c"))
    (root / "docs/experiments.html").write_text(body, encoding="utf8")
