"""Offline consistency checks for the target study, no new rendering or model downloads."""

import json
from pathlib import Path

import numpy as np

from ..data import digest
from . import chain, retrieval, revisit, route
from .retrieval import read_records


def expect(condition, problem):
    if not condition:
        raise ValueError(problem)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def verify_retrieval(out):
    from .encode import SETS, SOURCES_BOP

    original = read(out / "pilot.json")
    locked = read(out / "frozen.json")
    dev = out / "lmo.csv"
    expect(retrieval.lock(read_records(dev), dev) == locked, "LM-O selection mismatch")
    expect({**original, "source": locked["source"]} == locked, "First rule changed on transfer")
    counts = {"lmo": (661, 1498), "hope_val": (310, 920), "ycbv": (1760, 4125), "hb": (3054, 6769)}
    for key in SETS:
        path = out / f"{key}.csv"
        summary = read(path.with_suffix(".json"))
        meta = summary["meta"]
        expect((summary["queries"], meta["regions"]) == counts[key], "Changed BOP cohort")
        expect(meta["archive"] == SOURCES_BOP[key]["sha256"], "BOP input hash mismatch")
        expect(
            retrieval.summarize(key, path, meta, locked["selected"]) == summary,
            "Retrieval table mismatch",
        )
        tasks = set()
        frames = set()
        refs = set()
        for r in read_records(path):
            i, j, sid, obj = map(int, (r["first"], r["second"], r["scene"], r["target"]))
            expect(
                (sid, i, obj) not in tasks and i < j and int(r["n1"]) >= 3, "Invalid retrieval key"
            )
            tasks.add((sid, i, obj))
            frames.update(((sid, i), (sid, j)))
            if r["reference"] == "unavailable":
                continue
            ref_scene, ref_frame, _ = map(int, r["reference"].split("/"))
            if key == "hope_val":
                expect(ref_scene != sid, "HOPE fold used self reference")
            else:
                expect(ref_scene == sid and ref_frame < i, "Bad reference chronology")
                refs.add((ref_scene, ref_frame))
            for name in retrieval.DESCRIPTORS:
                for suffix in ("1", "2"):
                    value = float(r[name + "_score" + suffix])
                    gap = float(r[name + "_gap" + suffix])
                    expect(
                        -1.001 <= value <= 1.001 and 0 <= gap <= 2.001, "Invalid retrieval score"
                    )
        expect(not (frames & refs), "Reference leakage")
    revision = revisit.freeze(out)
    expect(revision == read(out / "revisit.json"), "Retrieval revision not frozen")
    transfer = read(out / "transfer.json")
    hb = read_records(out / "hb.csv")
    params = {k: revision["selected"][k] for k in ("floor", "delta")}
    scenes = sorted({r["scene"] for r in hb}, key=int)
    expected = dict(
        selected=params,
        source=digest(out / "revisit.json"),
        rows=digest(out / "hb.csv"),
        scores=revisit.stats(hb, **params),
        by_scene={s: revisit.stats([r for r in hb if r["scene"] == s], **params) for s in scenes},
    )
    expect(transfer == expected and len(scenes) == 13, "Bad independent transfer")
    print("Verified 5,785 reference queries on four BOP collections and both selection rounds.")


def verify_development(out):
    from .pilot import metrics

    actions = out / "pilot.csv"
    observations = out / "localization.csv"
    rows = read_records(actions)
    diagnostic = read_records(observations)
    expected = dict(
        **metrics(rows, diagnostic), sha256=digest(actions), diagnostics=digest(observations)
    )
    expect(len(rows) == 9600 and expected == read(out / "pilot.json"), "Pilot mismatch")
    expect(
        len(diagnostic) == 960 and len({(r["seed"], r["query"]) for r in diagnostic}) == 960,
        "Pilot ID mismatch",
    )


def verify_data(base):
    from .collect import load
    from .world import layout

    ground = read(base / "grounder.json")
    projection = read(base / "projection.json")
    expect(
        ground["sha256"] == digest(base / "grounder.npz") == projection["grounder"],
        "Grounder hash mismatch",
    )
    expect(projection["sha256"] == digest(base / "projection.npz"), "Projection hash mismatch")
    expect(
        ground["training_sha256"] == digest(base / "obs/train.npz")
        and projection["features"] == digest(base / "stats/train.npz"),
        "Training assets changed",
    )
    seen = set()
    for split in ("train", "dev", "test"):
        d = load(split, base)
        # Verify locally, including the release-relative checkpoint path.
        meta = read(base / "stats" / f"{split}.json")
        expect(
            meta["grounder"] == ground["sha256"]
            and meta["inputs"] == digest(base / "obs" / f"{split}.npz")
            and meta["sha256"] == digest(base / "stats" / f"{split}.npz")
            and meta["split"] == split,
            "Invalid projection features",
        )
        with np.load(base / "stats" / f"{split}.npz", allow_pickle=False) as z:
            expect(np.array_equal(z["seed"], d["seed"]), "Features have different keys")
            expect(np.isfinite(z["x"]).all() and np.isfinite(z["raw"]).all(), "Bad feature value")
        seeds = set(d["seed"].tolist())
        expect(not seen & seeds, "Simulator seed leakage")
        seen |= seeds
        for i in range(len(d["seed"])):
            t = layout(split, i)
            expect(
                np.array_equal(t.colors, d["swatches"][i]) and len(set(map(tuple, t.colors))) == 3,
                "Prompt order mismatch",
            )
    return seen


def verify_primary(out, base):
    lock = route.checked_lock(out)
    for split in ("dev", "test"):
        trials = route.load(out, split)
        bank = read(out / f"{split}_bank.json")
        expect(
            bank["frames"] == digest(base / "obs" / f"{split}.npz")
            and bank["features"] == digest(base / "stats" / f"{split}.npz"),
            "Camera bank changed",
        )
        with np.load(base / "obs" / f"{split}.npz", allow_pickle=False) as z:
            colors = z["swatches"].reshape(-1, 3)
            y = z["labels"]
            areas = np.stack([(y == j).sum((-1, -2)) for j in (1, 2, 3)], axis=1).reshape(-1, 4)
        with np.load(base / "stats" / f"{split}.npz", allow_pickle=False) as z:
            counts = z["counts"].reshape(-1, 4)
        for i, t in enumerate(trials):
            v = t.sensors
            expect(v["chip"] == colors[i].tobytes().hex(), "Bad query color")
            for j in range(4):
                expect(
                    t.cues[j].support == counts[i, j] and int(v["gt" + str(j)]) == areas[i, j],
                    "Support audit mismatch",
                )
            for r in t.actions.values():
                expect(
                    abs(float(r["dx"])) <= 90 and abs(float(r["dy"])) <= 135, "Action out of range"
                )
                good = bool(int(r["placed"])) and not (int(r["wrong"]) or int(r["disturbed"]))
                expect(good == bool(int(r["clean"])) == (r["reason"] == "ok"), "Invalid clean flag")
                expect(
                    not int(r["placed"]) or (int(r["lifted"]) and float(r["miss"]) <= 24.0),
                    "Impossible placement",
                )
        rows = route.decisions(trials, lock)
        path = out / f"{split}.csv"
        expect(
            [{k: str(v) for k, v in row.items()} for row in rows] == read_records(path),
            "Policy decisions differ from receipts",
        )
        expected = dict(
            split=split,
            sha256=digest(path),
            bank=digest(out / f"{split}_bank.json"),
            lock=digest(out / "frozen.json"),
            **route.summary(trials, rows),
        )
        expect(expected == read(path.with_suffix(".json")), "Paired report mismatch")
        expect(
            expected["scores"]["random"]["reads"] == expected["scores"]["active"]["reads"],
            "Unequal random budget",
        )
    print(
        "Verified all 3,600 held-out color instructions, 39,600 branch scores and clustered intervals."
    )


def verify_chain(out, seen):
    for split in ("dev", "test"):
        path = out / f"{split}.csv"
        rows = read_records(path)
        start, n = chain.SETS[split]
        width = len(chain.MODES)
        expect(
            len(rows) == n * width and not seen.intersection(range(start, start + n)),
            "Bad mission split",
        )
        seen.update(range(start, start + n))
        for i in range(n):
            group = rows[i * width : (i + 1) * width]
            item = chain.mission(split, i)
            expect(
                tuple(r["mode"] for r in group) == chain.MODES
                and len({r["fork"] for r in group}) == 1,
                "Not paired from one initial state",
            )
            for r in group:
                expect(
                    (int(r["seed"]), int(r["first"]), int(r["second"]), int(r["screen"]))
                    == (start + i, *item.order, item.screen),
                    "Mission key mismatch",
                )
                expect(int(r["steps"]) == 212, "Invalid two-pick budget")
                success = all(int(r[k]) for k in ("clean1", "clean2", "retained", "safe"))
                expect(success == bool(int(r["ok"])), "Sequence endpoints disagree")
                calls = 0
                for s in ("1", "2"):
                    views = r["views" + s].split("-")
                    expect(
                        len(views) == len(set(views)) and r["selected" + s] in views,
                        "Unacquired view",
                    )
                    expect(views[0] == ("2" if r["mode"] == "side" else "0"), "Wrong camera start")
                    expect(len(views) <= (3 if r["mode"] == "escalate" else 2), "Too many reads")
                    calls += len(views) - 1
                expect(calls == int(r["reads"]), "Mission cost mismatch")
        scores = chain.metrics(rows)
        expect(
            read(path.with_suffix(".json"))
            == dict(split=split, sha256=digest(path), scores=scores),
            "Mission statistics mismatch",
        )
        if split == "dev":
            expect(
                read(out / "frozen.json") == chain.lock(out, scores), "Mission selection mismatch"
            )
    print("Verified 480 ordered two-pick missions across six sensing policies.")


def strings(rows):
    return [{k: str(v) for k, v in row.items()} for row in rows]


def verify_four(out, seen):
    from . import four
    from .quartet import SETS, WIDTHS, problem

    config = read(out / "frozen.json")
    expect(config == four.freeze(out, read_records(out / "dev.csv")), "Transfer freeze changed")
    pilot = read(out / "pilot.json")
    expect(
        pilot["grid"] == config["grid"][:12]
        and pilot["selected"] == four.BASE
        and all(pilot[k] == config[k] for k in ("dev", "policy", "world", "cost")),
        "Original acquisition development grid changed",
    )
    for split in ("dev", "test"):
        path = out / f"{split}.csv"
        raw = out / f"{split}_rgb.npz"
        decisions = out / f"{split}_decisions.csv"
        start, n = SETS[split]
        rows = read_records(path)
        seeds = range(start, start + n)
        expect(len(rows) == 4 * n and not seen.intersection(seeds), "Invalid four-object split")
        seen.update(seeds)
        with np.load(raw, allow_pickle=False) as z:
            rgb = z["rgb"]
            expect(
                rgb.shape == (n, 4, 64, 64, 3)
                and rgb.dtype == np.uint8
                and np.array_equal(z["seed"], list(seeds)),
                "Wrong four-object sensor archive",
            )
        for i in range(n):
            task, sides, _ = problem(split, i)
            for j in range(4):
                r = rows[4 * i + j]
                expect(
                    tuple(
                        int(r[k])
                        for k in ("seed", "query", "width", "screen_a", "screen_b", "near")
                    )
                    == (start + i, j, WIDTHS[j], *sides, int(task.near))
                    and r["chip"] == task.colors[j].tobytes().hex(),
                    "Wrong four-object setup",
                )
                for k in "01234":
                    ok, placed, lifted, wrong = [
                        int(r[what + k]) for what in ("ok", "placed", "lifted", "wrong")
                    ]
                    miss, shift = float(r["miss" + k]), float(r["shift" + k])
                    expect(
                        (not placed or (lifted and miss <= 24))
                        and bool(ok)
                        == (r["reason" + k] == "ok")
                        == bool(placed and not wrong and shift <= 20)
                        and 0 <= miss < 1000
                        and 0 <= shift < 1000,
                        "Four-object verdict mismatch",
                    )
                    if k != "4":
                        expect(
                            0 <= int(r["n" + k]) <= 4096 and np.isfinite(float(r["risk" + k])),
                            "Invalid visual evidence",
                        )
        plans = four.plans(rows, config["selected"])
        expect(strings(plans) == read_records(decisions), "Four-object requests differ")
        expected = dict(
            split=split,
            sha256=digest(path),
            cameras=digest(raw),
            paths=digest(decisions),
            **four.metrics(rows, plans),
        )
        expect(read(path.with_suffix(".json")) == expected, "Transfer report mismatch")
    print("Verified 2,400 held-out four-object instructions, 12,000 branches and both grids.")


def verify_transfer(out):
    from . import confidence, transfer

    locked, cross = confidence.freeze(out)
    expect(read(out / "confidence.json") == locked, "Fitted confidence selection changed")
    expect(read_records(out / "cross.csv") == strings(cross), "Cross-fitted decisions changed")
    report = read(out / "tless.json")
    expected, decisions = transfer.summarize(out, locked, report["features"])
    expect(expected == report and len(decisions) == 2018, "Unexpected T-LESS transfer")
    expect(
        strings(decisions) == read_records(out / "tless_decisions.csv"), "T-LESS decisions differ"
    )
    tasks, refs, test = set(), set(), set()
    for r in read_records(out / "tless.csv"):
        key = r["scene"], r["first"], r["target"]
        expect(
            key not in tasks and int(r["first"]) < int(r["second"]),
            "Duplicate or unordered request",
        )
        tasks.add(key)
        test.update((r["scene"], r[t]) for t in ("first", "second"))
        if r["ref"] == "unavailable":
            continue
        scene, frame, _ = r["ref"].split("/")
        refs.add((scene, frame))
        expect(scene == r["scene"] and int(frame) < int(r["first"]), "T-LESS reference leakage")
        for m in transfer.point.METHODS:
            for v in ("1", "2"):
                hit = int(r[m + "_hit" + v])
                expect(
                    0 <= int(r[m + "_p" + v]) < transfer.point.W * transfer.point.H
                    and hit in (0, 1)
                    and (not hit or int(r["pixels" + v]) > 0),
                    "Invalid T-LESS prediction",
                )
    expect(not refs.intersection(test) and len(report["by_scene"]) == 20, "T-LESS folds overlap")
    print("Verified 4,424 cross-fitted predictions and 2,018 independent T-LESS queries.")


def verify(root=Path(".")):
    from . import budget, timing
    from .check_assets import check

    root = Path(root)
    base = root / "examples/target"
    out = root / "results/target"
    manifest = read(out / "reproduction.json")
    groups = manifest["sha256"]
    entries = [(Path(k), v) for files in groups.values() for k, v in files.items()]
    expect(
        len(entries) == len({k for k, _ in entries}) == manifest["matched_files"] == 65,
        "Unexpected number of independent rerun records",
    )
    for path, sha in entries:
        expect(
            ".." not in path.parts
            and path.parts[:2] in (("examples", "target"), ("results", "target"))
            and digest(root / path) == sha,
            f"Recomputed file changed: {path}",
        )
    print("Verified the 65-file same-host reproduction manifest.")
    verify_retrieval(out / "bop")
    verify_development(out)
    seen = verify_data(base)
    verify_primary(out, base)
    verify_chain(out / "chain", seen)
    verify_four(out / "four", seen)
    verify_transfer(out / "point")
    local = read(out / "timing/report.json")
    expect(
        local == timing.summary(out / "timing/calls.csv", out, local["environment"]),
        "CPU timing table differs from raw events",
    )
    print("Verified the order, views, actions and duration summaries for 32,400 CPU calls.")
    comparison, draws = budget.compute(out)
    expect(
        strings(draws) == read_records(out / "budget.csv")
        and {**comparison, "sha256": digest(out / "budget.csv")} == read(out / "budget.json"),
        "Matched-budget draws differ from the executed actions",
    )
    print("Verified component ablations and 4,000 matched-budget schedules per control.")
    check(root)


if __name__ == "__main__":
    verify()
