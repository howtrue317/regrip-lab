"""Audit pointing queries, playback data, RGB sheets and video digests offline."""

import base64
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import digest
from .retrieval import read_records
from .verify import expect, read


def pointing(folder):
    from . import point

    locked = read(folder / "frozen.json")
    expect(locked == point.lock(folder), "Pointing rule changed")
    for name, n in (("lmo", 661), ("ycbv", 1760), ("hope_val", 310), ("hb", 1693)):
        path = folder / f"{name}.csv"
        expected = read(path.with_suffix(".json"))
        expect(
            point.summarize(name, path, locked, expected["features"]) == expected,
            "Bad pointing scores",
        )
        rows = read_records(path)
        expect(
            len(rows) == n and len({(r["scene"], r["first"], r["target"]) for r in rows}) == n,
            "Point query count or identity mismatch",
        )
        old = set(np.linspace(0, 339, 100, dtype=int))
        for r in rows:
            seq, f1, f2 = map(int, (r["scene"], r["first"], r["second"]))
            sr, ref, _ = map(int, r["ref"].split("/"))
            expect(
                f1 < f2 and ((seq != sr) if name == "hope_val" else (seq == sr and ref < f1)),
                "Pointing reference reused",
            )
            if name == "hb":
                expect(not old.intersection([f1, f2, ref]), "HB frames overlap earlier retrieval")
            for method in point.METHODS:
                for suffix in ("1", "2"):
                    value = int(r[f"{method}_p{suffix}"])
                    hit = int(r[f"{method}_hit{suffix}"])
                    expect(
                        0 <= value < point.H * point.W and hit in (0, 1), "Grid location mismatch"
                    )
                    expect(not hit or int(r[f"pixels{suffix}"]) > 0, "Invalid hit without target")
    print("Verified 4,424 proposal-free pointing queries and disjoint HB frames.")


def sprites(home, base, out):
    atlas = read(home / "atlas.json")
    scores = read(out / "test.json")["scores"]["active"]
    expect(
        (atlas["live_actions"], atlas["live_reads"], atlas["live_swaps"])
        == (scores["n"], scores["reads"], scores["changed"]),
        "Sensor cost mismatch",
    )
    for name, sha in atlas["sheets"].items():
        expect(digest(home / name) == sha, "Sheet digest mismatch")
    with np.load(base / "obs/test.npz", allow_pickle=False) as d:
        rgb = d["rgb"]
        labels = d["labels"]
    with np.load(base / "stats/test.npz", allow_pickle=False) as z:
        counts = z["counts"].reshape(-1, 4)
    for idx in range(12):
        start = idx * 100
        for mask, kind in enumerate(("rgb", "mask")):
            path = home / f"{kind}-{idx:02d}.png"
            with Image.open(path) as image:
                im = np.array(image)
            block = (
                im.reshape(-1, 64, 10, 4, 64, 3)
                .transpose(0, 2, 3, 1, 4, 5)
                .reshape(-1, 4, 64, 64, 3)
            )
            if mask:
                # Red channel identifies background, correct, false positive and false negative.
                r = block[..., 0]
                target = (
                    labels[start : start + 100, None] == np.arange(1, 4)[None, :, None, None, None]
                )
                expect(
                    np.array_equal((r == 109) | (r == 165), target.reshape(r.shape)),
                    "Mask reference pixels disagree",
                )
                got = ((r == 109) | (r == 254)).sum((-1, -2))
                expect(
                    np.array_equal(got, counts[3 * start : 3 * (start + 100)]),
                    "Predicted area mismatch",
                )
            else:
                expect(np.array_equal(block, rgb[start : start + 100]), "RGB sheet mismatch")


def four_sprites(home, out):
    atlas = read(home / "four-atlas.json")
    scores = read(out / "four/test.json")["scores"]
    for name in ("original", "revised"):
        expect(
            atlas["callbacks"][name]
            == dict(attempts=2400, clean=scores[name]["clean"], reads=scores[name]["reads"]),
            "Four-object live policy count mismatch",
        )
    source = out / "four/test_rgb.npz"
    expect(digest(source) == atlas["source"], "Four-object camera bank changed")
    with np.load(source, allow_pickle=False) as z:
        rgb = z["rgb"]
    for i in range(6):
        file = home / f"four-{i:02d}.png"
        expect(digest(file) == atlas["sheets"][file.name], "Four-object sheet digest mismatch")
        with Image.open(file) as image:
            block = np.array(image).reshape(10, 64, 10, 4, 64, 3).transpose(0, 2, 3, 1, 4, 5)
        expect(
            np.array_equal(block.reshape(-1, 4, 64, 64, 3), rgb[i * 100 : i * 100 + 100]),
            "Four-object RGB sheet mismatch",
        )


def traces(base, out):
    meta = read(out / "walk.json")
    path = base / "walk.npz"
    expect(
        meta["sha256"] == digest(path)
        and meta["branches"] == digest(out / "test_branches.csv")
        and meta["source"] == digest(out / "test.csv"),
        "Bad playback manifest",
    )
    with np.load(path, allow_pickle=False) as z:
        index = z["index"]
        poses = np.cumsum(z["step"], axis=1, dtype=np.int32)
        goal = z["goal"]
    expect(
        index.shape == (3600, 2)
        and poses.shape == (meta["traces"], 106, 13)
        and np.array_equal(np.unique(index), np.arange(len(poses))),
        "Missing trajectories",
    )
    expect(
        np.array_equal(poses[index[:, 0], :31], poses[index[:, 1], :31]),
        "Different playback prefixes",
    )
    rows = read_records(out / "test.csv")
    raw = read_records(out / "test_branches.csv")
    bank = {(r["seed"], r["query"], r["method"]): r for r in raw}
    dest = np.column_stack((goal, np.zeros(len(goal))))
    for i, r in enumerate(rows):
        for j, key in enumerate(("single", "active")):
            score = bank[r["seed"], r["query"], r[key]]
            start = 4 + 3 * int(r["query"])
            end = poses[index[i, j], -1, start : start + 3]
            distance = np.linalg.norm(end - dest[i // 3]) / 2
            expect(
                abs(distance - float(score["miss"])) < 0.76, "Trace deviates beyond rounding bound"
            )


def films(home, out):
    from .site import CLIPS

    for name in CLIPS:
        meta = read(home / f"{name}.json")
        for ext, sha in meta["artifacts"].items():
            expect(digest(home / (name + ext)) == sha, "Movie assets changed")
        a, b = meta["series"]
        with np.load(home / f"{name}.npz", allow_pickle=False) as z:
            x = z[a["method"] + "_xyz"]
            y = z[b["method"] + "_xyz"]
            expect(
                x.shape == y.shape == (meta["steps"], 4 if name == "four" else 3, 3)
                and np.array_equal(x[:31], y[:31]),
                "Initial movie states do not match",
            )
            for method in meta["series"]:
                for s in method["stages"]:
                    for sensor in s["sensors"]:
                        field = f"{method['method']}_{s['stage']}_{sensor['index']}_mask"
                        expect(
                            int(z[field].sum()) == sensor["pixels"], "Movie segmentation mismatch"
                        )
        if name == "four":
            idx = (meta["seed"] - 8080000) * 4 + meta["query"]
            r = read_records(out / "four/test.csv")[idx]
            path = read_records(out / "four/test_decisions.csv")[idx]
            for method in meta["series"]:
                m = method["method"]
                s = method["stages"][0]
                k = path[m]
                expect(
                    s["chip"] == r["chip"]
                    and s["selected"] == int(k)
                    and path[m + "_path"]
                    == "-".join(str(sensor["index"]) for sensor in s["sensors"])
                    and bool(int(r["ok" + k])) == method["success"]
                    and s["reason"] == r["reason" + k]
                    and abs(s["miss"] - float(r["miss" + k])) < 1e-4,
                    "Four-object movie differs from trajectory",
                )
        elif meta["query"] is None:
            matches = [
                r for r in read_records(out / "chain/test.csv") if int(r["seed"]) == meta["seed"]
            ]
            official = {r["mode"]: r for r in matches}
            for method in meta["series"]:
                r = official[method["method"]]
                expect(bool(int(r["ok"])) == method["success"], "Sequence video outcome mismatch")
                for i, s in enumerate(method["stages"], 1):
                    expect(
                        float(r[f"miss{i}"]) == s["miss"] and r[f"reason{i}"] == s["reason"],
                        "Sequence video miss differs",
                    )
        else:
            r = read_records(out / "test.csv")[(meta["seed"] - 8030000) * 3 + meta["query"]]
            branches = {
                v["method"]: v
                for v in read_records(out / "test_branches.csv")
                if v["seed"] == r["seed"] and v["query"] == r["query"]
            }
            for method in meta["series"]:
                row = branches[r[method["method"]]]
                s = method["stages"][0]
                expect(
                    int(row["clean"]) == method["success"]
                    and abs(float(row["miss"]) - s["miss"]) < 1e-4
                    and row["reason"] == s["reason"],
                    "Movie branch differs",
                )


def check(root=Path(".")):
    root = Path(root)
    out = root / "results/target"
    base = root / "examples/target"
    media = root / "docs/media/targets"
    pointing(out / "point")
    traces(base, out)
    sprites(media, base, out)
    four_sprites(media, out)
    films(media, out)
    body = (root / "docs/targets.html").read_text(encoding="utf8")
    raw = body.split('id="receipts">', 1)[1].split("</script>", 1)[0]
    from importlib.resources import files

    from .site import payload

    template = files("regrip").joinpath("targets.html").read_text(encoding="utf8")
    expect(
        body == template.replace("@@TARGETS@@", raw),
        "The published page is behind the template. Run regrip target site.",
    )
    saved, current = json.loads(raw), payload(root)

    # Compression libraries need not choose the same deflate blocks across platforms.
    def trace_bytes(d):
        return zlib.decompress(base64.b64decode(d["walk"].pop("stream"), validate=True))

    expect(
        trace_bytes(saved) == trace_bytes(current) and saved == current,
        "Explorer differs from release data",
    )
    print("Verified playback, 14,400 masks, 2,400 transfer views, six videos and the site.")


if __name__ == "__main__":
    check()
