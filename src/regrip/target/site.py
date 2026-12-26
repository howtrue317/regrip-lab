"""Build a no-server explorer of the frozen outcomes and every recorded playback."""

import base64
import json
import zlib
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import chain, route
from .retrieval import read_records

CLIPS = ("rescue", "color", "sequence", "third", "four", "loss")
REASONS = ("ok", "no_lift", "miss", "disturbed", "wrong_lift", "held", "unstable")
STRATA = ("apart_clear", "apart_screen", "near_clear", "near_screen")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def action(r):
    return [
        int(r["clean"]),
        round(float(r["miss"]), 2),
        round(float(r["shift"]), 2),
        REASONS.index(r["reason"]),
        round(float(r["dx"]), 3),
        round(float(r["dy"]), 3),
    ]


def primary(out):
    trials = route.load(out, "test")
    records = read_records(out / "test.csv")
    items = []
    for t, row in zip(trials, records, strict=True):
        items.append(
            [
                row["chip"],
                STRATA.index(row["stratum"]),
                [v.support for v in t.cues],
                [v.risk for v in t.cues],
                [int(t.sensors[f"gt{k}"]) for k in range(4)],
                [action(t.actions["raw" + str(k)]) for k in range(4)],
                action(t.actions["color"]),
                int(row["active_request"]),
                int(row["active"][-1]),
            ]
        )
    return items


def stages(out):
    rows = read_records(out / "chain/test.csv")
    items = []
    for n in range(0, len(rows), len(chain.MODES)):
        block = rows[n : n + len(chain.MODES)]
        r = block[0]
        scores = []
        for row in block:
            pair = []
            for i in ("1", "2"):
                pair.append(
                    [
                        row["views" + i],
                        int(row["selected" + i]),
                        REASONS.index(row["reason" + i]),
                        round(float(row["miss" + i]), 2),
                    ]
                )
            scores.append([int(row["ok"]), round(float(row["neighbor_mm"]), 2), *pair])
        items.append([int(r["screen"]), r["chip1"], r["chip2"], scores])
    return items


def four_objects(out):
    src = out / "four"
    rows = read_records(src / "test.csv")
    paths = read_records(src / "test_decisions.csv")
    items = []
    for r, path in zip(rows, paths, strict=True):
        views = [
            [
                int(r["n" + k]),
                float(r["risk" + k]),
                REASONS.index(r["reason" + k]),
                round(float(r["miss" + k]), 2),
                round(float(r["shift" + k]), 2),
            ]
            for k in "0123"
        ]
        items.append(
            [
                r["chip"],
                int(r["screen_a"]),
                int(r["screen_b"]),
                int(r["near"]),
                views,
                *[
                    [int(path[key]), path[key + "_path"]]
                    for key in ("original", "revised", "sweep")
                ],
            ]
        )
    return dict(items=items, stats=read(src / "test.json"))


def playback(root):
    with np.load(root / "examples/target/walk.npz", allow_pickle=False) as z:
        raw = z["step"].astype("<i2").tobytes()
        payload = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
        return dict(index=z["index"].tolist(), goals=z["goal"].tolist(), stream=payload)


def field_study(out, key):
    r = read(out / f"bop/{key}.json")
    p = read(out / f"point/{key}.json")
    revised = read(out / "bop/revisit.json")["selected"]["scores"]
    hb = read(out / "bop/transfer.json")
    extra = hb["scores"] if key == "hb" else revised[key]
    return dict(retrieval={**r["scores"], "v2": extra}, point=p["scores"])


def payload(root):
    out = root / "results/target"
    media = root / "docs/media/targets"
    return dict(
        items=primary(out),
        stages=stages(out),
        walk=playback(root),
        stats=read(out / "test.json"),
        chain=read(out / "chain/test.json")["scores"],
        four=four_objects(out),
        transfer=read(out / "point/tless.json"),
        field={k: field_study(out, k) for k in ("lmo", "ycbv", "hope_val", "hb")},
        clips={key: read(media / f"{key}.json") for key in CLIPS},
    )


def build(root=Path(".")):
    template = files("regrip").joinpath("targets.html").read_text(encoding="utf8")
    data = json.dumps(payload(root), separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    path = root / "docs/targets.html"
    path.write_text(template.replace("@@TARGETS@@", data.replace("<", "\\u003c")), encoding="utf8")
    print("Built", path.name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
