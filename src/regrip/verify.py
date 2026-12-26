"""Check the published experiment without loading PyTorch or opening a display."""

import csv
import json
from pathlib import Path

import numpy as np

from .data import digest, read_split
from .futures import CHANNELS, HORIZONS, PARTITIONS, read_targets
from .protocol import ACTIONS, COUNTS, JIG_BASE, SPLITS


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_json(path):
    return path.read_text(encoding="utf-8")


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_training(scenes, res):
    quality = json.loads(read_json(res / "quality.json"))
    d = read_split(scenes, "train")
    count = d["outcomes"].sum(1)
    pairs = count * (len(ACTIONS) - count)
    require(quality["sha256"] == digest(scenes / "train.npz"), "Coverage data mismatch")
    require(quality["partition"] == "train" and quality["n"] == len(count), "Bad coverage split")
    require(quality["pairs"] == int(pairs.sum()), "Pair count mismatch")
    require({r["stratum"] for r in quality["strata"]} == set(d["group"]), "Coverage strata")
    for r in quality["strata"]:
        keep = d["group"] == r["stratum"]
        require(
            r["scenes"] == keep.sum()
            and r["unsolved"] == (count[keep] == 0).sum()
            and r["multiple_wins"] == (count[keep] > 1).sum()
            and r["preference_pairs"] == pairs[keep].sum(),
            "Training coverage mismatch",
        )
    base = json.loads(read_json(res / "seeds.json"))["runs"]
    ranked = json.loads(read_json(res / "ranking.json"))["runs"]
    require(len(base) == len(ranked) == 3, "Expected three ranking controls")
    for ref, r in zip(base, ranked):
        require(
            ref["seed"] == r["seed"] and ref["weights"] == r["bce_hash"], "Unmatched BCE control"
        )
        for split in ("test", "shift"):
            x = r[split]
            diff = x["bce_rank"] - x["bce"]
            require(
                x["bce"] == ref[split] and np.isclose(diff, x["paired"]["delta"]),
                "Ranking result mismatch",
            )


def verify_forecast(examples, res):
    study = json.loads(read_json(res / "forecast.json"))
    require(study["encoder"] == digest(examples / "weights/fusion.npz"), "Forecast encoder")
    require(
        tuple(study["horizons"]) == HORIZONS and tuple(study["channels"]) == CHANNELS,
        "Invalid forecast channels",
    )
    require(len(study["weights"]) == 9, "Missing forecast heads")
    for k, h in study["weights"].items():
        require(digest(examples / "forecast" / f"{k}.npz") == h, "Forecast head mismatch")
    for split in PARTITIONS:
        path = examples / "futures"
        require(digest(path / f"{split}.npz") == study["labels"][split], "Future labels checksum")
        seeds = np.arange(COUNTS[split]) + SPLITS[split]
        read_targets(examples / "scenes", path, split, seeds)
    for split in ("test", "shift"):
        scores = study["splits"][split]
        require(
            scores["scenes"] == COUNTS[split] and len(scores["runs"]) == 3, "Forecast sample count"
        )
        for mode in ("blind", "phase", "conditioned"):
            for field in ("xyz_mm", "gap_mae_mm"):
                require(
                    np.isclose(
                        np.mean([r[mode][field] for r in scores["runs"]]), scores[mode][field]
                    ),
                    "Forecast average",
                )


def verify_plan(examples, res):
    from .baselines import is_holding

    plan = json.loads(read_json(res / "plan.json"))
    require(plan["encoder"] == digest(examples / "weights/fusion.npz"), "Plan encoder")
    require(len(plan["weights"]) == 3, "Missing planning heads")
    for name, h in plan["weights"].items():
        require(h == digest(examples / "forecast" / f"{name}.npz"), "Plan weights")
    decisions = rows(res / "plan.csv")
    require(len(decisions) == COUNTS["test"] + COUNTS["shift"], "Planning decisions")
    for split in ("test", "shift"):
        d = read_split(examples / "scenes", split)
        rec = [r for r in decisions if r["split"] == split]
        require([int(r["seed"]) for r in rec] == list(d["seed"]), "Wrong planning seeds")
        lift = np.asarray([[float(r["lift_mm_" + a]) for a in ACTIONS[1:]] for r in rec])
        require(np.isfinite(lift).all(), "Invalid lifts")
        act = np.where(is_holding(d["trace"]), 0, 1 + lift.argmax(axis=1))
        require([ACTIONS[i] for i in act] == [r["lift"] for r in rec], "Invalid lift choice")
        table = plan["splits"][split]
        for name in ("color", "fusion", "lift"):
            ok = [int(d["outcomes"][i, ACTIONS.index(r[name])]) for i, r in enumerate(rec)]
            require(ok == [int(r[name + "_ok"]) for r in rec], "Plan outcome mismatch")
            require(
                sum(ok) == table["policies"][name]["hits"]
                and np.isclose(np.mean(ok), table["policies"][name]["success"]),
                "Plan score",
            )


def verify(root):
    root = Path(root)
    scenes = root / "examples/scenes"
    weights = root / "examples/weights"
    res = root / "results"
    ids = set()
    source = {}
    for split in SPLITS:
        h = digest(scenes / f"{split}.npz")
        source[split] = h
        require(
            h == json.loads(read_json(scenes / f"{split}.json"))["sha256"],
            f"Data checksum: {split}",
        )
        d = read_split(scenes, split)
        require(len(d["seed"]) == COUNTS[split], f"Incomplete split: {split}")
        require(ids.isdisjoint(d["seed"]), f"Overlapping split: {split}")
        ids.update(d["seed"])
    for fn, table in [("metrics", "decisions"), ("audit", "audit")]:
        bundle = json.loads(read_json(res / f"{fn}.json"))
        for model, h in bundle["weights"].items():
            meta = json.loads(read_json(weights / f"{model}.json"))
            require(digest(weights / f"{model}.npz") == h == meta["sha256"], f"Weights: {model}")
            require(
                meta.get("training_sha256", meta.get("data", {}).get("train")) == source["train"],
                f"Training source: {model}",
            )
        entries = rows(res / f"{table}.csv")
        require(len(entries) == sum(COUNTS[k] for k in bundle["splits"]), "Missing score rows")
        for split, stats in bundle["splits"].items():
            require(source[split] == stats["dataset_sha256"], "Scored data mismatch")
            group = [r for r in entries if r["split"] == split]
            d = read_split(scenes, split)
            require([int(r["seed"]) for r in group] == list(d["seed"]), "Scene keys mismatch")
            require([r["group"] for r in group] == list(d["group"]), "Strata mismatch")
            if fn == "metrics":
                require(
                    np.array_equal(
                        d["outcomes"], [[int(r[f"ok_{a}"]) for a in ACTIONS] for r in group]
                    ),
                    "Fixed outcomes mismatch",
                )
            for k, scores in stats["policies"].items():
                if k in ("residual", "plane"):
                    successes = [int(r[k + "_failure"] == "ok") for r in group]
                else:
                    key = k if fn == "metrics" else k + "_action"
                    successes = [
                        int(d["outcomes"][i, ACTIONS.index(r[key])]) for i, r in enumerate(group)
                    ]
                if fn == "audit":
                    require(
                        successes == [int(r[k + "_ok"]) for r in group], "Audit decisions mismatch"
                    )
                require(
                    sum(successes) == scores["hits"]
                    and abs(np.mean(successes) - scores["success"]) < 1e-9,
                    f"Scores: {split}/{k}",
                )
    verify_training(scenes, res)
    verify_forecast(root / "examples", res)
    verify_plan(root / "examples", res)
    stress = rows(res / "sensitivity.csv")
    ref = [r for r in entries if r["split"] == "audit_shift"]
    require([r["seed"] for r in stress] == [r["seed"] for r in ref], "Wrong sensitivity seeds")
    for name in ["residual", "plane"]:
        require(
            [r["known_" + name] for r in stress] == [r[name + "_ok"] for r in ref],
            "Replayed calibration scores differ",
        )
    for name, m in json.loads(read_json(res / "sensitivity.json")).items():
        require(sum(int(r[name]) for r in stress) == m["hits"], f"Sensitivity score: {name}")
    plates = rows(res / "calibration.csv")
    comparison = json.loads(read_json(res / "calibration.json"))
    require(
        [int(r["seed"]) for r in plates] == list(range(JIG_BASE, JIG_BASE + 600)),
        "Wrong jig partition",
    )
    require(comparison["weights"] == digest(weights / "residual.npz"), "Jig head mismatch")
    for k, hits in comparison["hits"].items():
        require(sum(int(r[f"{k}_ok"]) for r in plates) == hits, "Jig outcomes mismatch")
    from .board import estimate

    with np.load(res / "plates.npz", allow_pickle=False) as z:
        require(len(z["images"]) == 12, "Wrong number of plate examples")
        for plate, r in zip(z["images"], plates):
            a, b, error = estimate(plate)
            ref = [float(r[k]) for k in ["estimated_yaw", "estimated_pitch", "rms_pixels"]]
            require(np.allclose([a, b, error], ref, atol=1.0e-5), "Plate calibration mismatch")
    print(
        f"Verified {len(ids):,} scene IDs, {len(ids) * len(ACTIONS):,} fixed branches, "
        f"{len(plates)} extra mount trials, model and scene checksums and release scores."
    )
    from .field.verify import verify as verify_field
    from .target.verify import verify as verify_target
    from .variation.factor_verify import verify as verify_factor
    from .variation.second import verify as verify_second
    from .variation.verify import verify as verify_variation

    verify_field(res / "field")
    verify_variation(root, ids)
    seen = verify_factor(root, ids)
    verify_second(root, seen)
    verify_target(root)
