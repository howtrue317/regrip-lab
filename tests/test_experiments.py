import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from regrip.data import digest
from regrip.learning import configure
from regrip.variation import second
from regrip.variation.policy import RecoveryPolicy
from regrip.variation.site import payload


def test_lazy_camera_path_matches_records_without_peeking():
    configure(0)
    d = second.load("examples/second", "test")
    policy = RecoveryPolicy()
    with Path("results/second/test.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    tested = set()
    for i, t in enumerate(second.cases("test")):
        row = rows[i]
        key = (row["carry"], row["sparse7_request"], row["sparse7_replace"])
        if key in tested:
            continue
        tested.add(key)
        calls = []

        def read(j=i):
            calls.append(1)
            return d["opposite"][j]

        a, ask, use = second.decide(
            policy, d["primary"][i], t.case.yaw, t.case.pitch, d["trace"][i], read, mode="sparse7"
        )
        assert len(calls) == ask == int(row["sparse7_request"])
        assert use == int(row["sparse7_replace"])
        if use:
            b = policy.decide(d["opposite"][i], t.case.yaw, t.case.pitch, d["trace"][i])
            np.testing.assert_array_equal(a, -b.correction_m)
        else:
            b = policy.decide(d["primary"][i], t.case.yaw, t.case.pitch, d["trace"][i])
            np.testing.assert_array_equal(a, b.correction_m)
    assert len(tested) == 4


def test_video_receipts_match_trajectories_and_tables():
    root = Path("docs/media/factors")
    for stem, spec in json.loads(Path("results/factor/gallery.json").read_text()).items():
        meta = json.loads((root / f"{stem}.json").read_text())
        table = Path("results") / spec["source"] / (spec["split"] + ".csv")
        assert digest(table) == meta["records_sha256"]
        a, b = meta["methods"]
        with table.open(newline="") as f:
            (r,) = [
                r
                for r in csv.DictReader(f)
                if int(r["seed"]) == meta["seed"]
                and r["view"] == meta["view"]
                and r.get("hand", "stock") == meta["hand"]
            ]
        with np.load(root / f"{stem}.npz", allow_pickle=False) as z:
            n = meta["decide_at"]
            np.testing.assert_array_equal(z[a][:n], z[b][:n])
            for k in (a, b):
                outcome = meta["results"][k]
                assert len(z[k]) == outcome["steps"]
                assert outcome["success"] == bool(int(r[k + "_ok"]))
                assert abs(outcome["distance_mm"] - float(r[k + "_mm"])) < 0.002
                assert z[k + "_mask"].shape == (64, 64)
        for suffix, h in meta["artifacts"].items():
            assert digest(root / (stem + suffix)) == h


def test_browser_payload_is_current_and_covers_all_cameras():
    body = Path("docs/experiments.html").read_text(encoding="utf8")
    data = json.loads(
        body.split('<script id="payload" type="application/json">')[1].split("</script>")[0]
    )
    live = payload(Path("."), Path("docs/media/factors"))
    # A different libpng release can encode the same 64x64 RGB bytes differently.
    sample = live.pop("requested")
    saved = data.pop("requested")
    assert len(sample) == len(saved) == 72
    for row, raw in zip(sample, saved, strict=True):
        for k in ("front", "back"):

            def rgb(x, key=k):
                buf = base64.b64decode(x.pop(key).split(",")[1], validate=True)
                with Image.open(io.BytesIO(buf)) as im:
                    return np.asarray(im).copy()

            np.testing.assert_array_equal(rgb(row), rgb(raw))
        assert row == raw
    assert data == json.loads(json.dumps(live))
    assert len(data["rows"]) == 8 and all(len(v) == 600 for v in data["rows"].values())
    assert 'href="experiments.html"' in Path("docs/index.html").read_text(encoding="utf8")
    for key in data["rows"]:
        with Image.open(Path("docs/media/factors") / (key.replace("/", "-") + ".png")) as im:
            assert im.size == (256 * data["cols"], 600 // data["cols"] * 64)
