"""Select policies on development results. Reconstruct the reports using public rows only."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from .retrieval import read_records, write_records
from .router import ANGLES, CENTERS, THRESHOLDS, Cue, decide
from .world import PARTITIONS

COST = 0.04
BRANCHES = ("legacy", "color", "oracle", *(f"{m}{k}" for k in range(4) for m in ("raw", "fit")))
SEED = 349781
SOURCE = (
    "world.py",
    "collect.py",
    "segment.py",
    "perception.py",
    "calibration.py",
    "features.py",
    "physics.py",
    "bank.py",
    "router.py",
    "route.py",
    "policy.py",
)
WEIGHTS = ("grounder", "projection")


@dataclass
class Trial:
    sensors: dict
    actions: dict
    cues: tuple

    def branch(self, view, center):
        return self.cues[view].source(center) + str(view)


def fingerprints(out):
    return dict(
        source={k: digest(Path(__file__).with_name(k)) for k in SOURCE},
        weights={k: digest(out.parent.parent / "examples/target" / (k + ".npz")) for k in WEIGHTS},
        dev=digest(out / "dev_bank.json"),
    )


def load(out, split):
    meta = json.loads((out / f"{split}_bank.json").read_text())
    viewfile = out / f"{split}_views.csv"
    branches = out / f"{split}_branches.csv"
    if (meta["split"], meta["sensors"], meta["branches"]) != (
        split,
        digest(viewfile),
        digest(branches),
    ):
        raise ValueError("Missing rows or incorrect split")
    views = read_records(viewfile)
    rows = read_records(branches)
    start, count = PARTITIONS[split]
    m = len(BRANCHES)
    if len(views) != count * 3 or len(rows) != len(views) * m or len(rows) != meta["rows"]:
        raise ValueError("Incomplete branch matrix")
    items = []
    for idx, v in enumerate(views):
        expected = (start + idx // 3, idx % 3)
        chunk = rows[idx * m : (idx + 1) * m]
        if any((int(r["seed"]), int(r["query"])) != expected for r in [v, *chunk]):
            raise ValueError("Observation / action key mismatch")
        if tuple(r["method"] for r in chunk) != BRANCHES:
            raise ValueError("Wrong action order")
        branches_by_name = {r["method"]: r for r in chunk}

        def xy(name):
            r = branches_by_name[name]
            return np.array([float(r["dx"]), float(r["dy"])])

        cues = tuple(
            Cue(k, xy("raw" + str(k)), xy("fit" + str(k)), int(v[f"n{k}"]), float(v[f"risk{k}"]))
            for k in range(4)
        )
        items.append(Trial(v, branches_by_name, cues))
    return items


def read_plan(t, rule):
    return decide(t.cues[0], t.cues.__getitem__, **rule)


def selected(t, rule):
    result = read_plan(t, rule)
    return t.branch(result.chosen.view, result.center), result.extra is not None


def evaluate(data, rule):
    clean, reads = 0, 0
    for t in data:
        name, ask = selected(t, rule)
        clean += int(t.actions[name]["clean"])
        reads += ask
    return {**rule, "clean": clean, "reads": reads, "utility": round(clean - COST * reads, 4)}


def single_trial(data, center):
    total, err = 0, 0.0
    for t in data:
        branch = t.actions[t.branch(0, center)]
        total += int(branch["clean"])
        oracle = t.actions["oracle"]
        err += min(100, np.hypot(*(float(branch[k]) - float(oracle[k]) for k in ("dx", "dy"))))
    return dict(center=center, clean=total, mean_capped_mm=round(float(err / len(data)), 5))


def freeze(out, data):
    singles = [single_trial(data, c) for c in CENTERS]
    main = max(singles, key=lambda r: (r["clean"], -r["mean_capped_mm"]))["center"]
    grid = [
        evaluate(data, dict(center=main, angle=a, gate=g, cut=c))
        for a in ANGLES
        for g, cuts in THRESHOLDS.items()
        for c in cuts
    ]

    def choice(key=None):
        choices = [r for r in grid if key is None or r["gate"] == key]
        win = max(choices, key=lambda r: (r["utility"], r["clean"], -r["reads"]))
        return {k: win[k] for k in ("center", "angle", "gate", "cut")}

    return dict(
        split="dev",
        cost=COST,
        selected=choice(),
        support=choice("support"),
        risk=choice("risk"),
        singles=singles,
        candidates=grid,
        **fingerprints(out),
    )


def checked_lock(out):
    lock = json.loads((out / "frozen.json").read_text())
    if lock != freeze(out, load(out, "dev")):
        raise ValueError("Policy or development evidence changed since freeze")
    return lock


def allocations(n, count):
    """Uniform without replacement. Spend exactly the active policy's aggregate budget."""
    chosen = np.zeros(n, bool)
    chosen[np.random.default_rng(SEED).permutation(n)[:count]] = True
    return chosen


def decisions(data, lock):
    main = lock["selected"]
    center = main["center"]
    k = sum(selected(t, main)[1] for t in data)
    random = allocations(len(data), k)
    rows = []
    for i, t in enumerate(data):
        r = {key: t.sensors[key] for key in ("seed", "query", "chip")}
        r["stratum"] = t.actions["oracle"]["stratum"]
        for name in ("legacy", "color", "oracle", "raw0", "fit0"):
            r[name] = name
        r["single"] = t.branch(0, center)
        for key, v in zip(("back", "right", "left"), (1, 2, 3), strict=True):
            r[key] = t.branch(v, center)
        for key, rule in (
            ("support", lock["support"]),
            ("risk", lock["risk"]),
            ("always", {**main, "gate": "always"}),
            ("random", {**main, "gate": "always" if random[i] else "never"}),
            ("active", main),
        ):
            result = read_plan(t, rule)
            r[key] = t.branch(result.chosen.view, center)
            r[key + "_request"] = result.extra.view if result.extra else 0
        rows.append(r)
    return rows


def paired(a, b):
    """Resample layouts, carrying all three prompts together within each stratum."""
    delta = (a - b).reshape(-1, 3).mean(1)
    rng = np.random.default_rng(SEED)
    draws = np.zeros(4000)
    for i in range(4):
        pool = delta[i::4]
        draws += pool[rng.integers(len(pool), size=(len(draws), len(pool)))].sum(1)
    lo, hi = np.quantile(draws / len(delta) * 100, [0.025, 0.975])
    return dict(
        wins=int((a > b).sum()),
        losses=int((a < b).sum()),
        delta_pp=round(float(delta.mean()) * 100, 4),
        ci_pp=[round(float(lo), 4), round(float(hi), 4)],
    )


def summary(data, rows):
    flags = ("clean", "placed", "wrong", "disturbed")
    result = {}
    values = {}
    methods = (
        "legacy",
        "color",
        "raw0",
        "fit0",
        "single",
        "back",
        "right",
        "left",
        "support",
        "risk",
        "random",
        "always",
        "active",
        "oracle",
    )
    strata = np.array([row["stratum"] for row in rows])
    for key in methods:
        obs = [t.actions[r[key]] for t, r in zip(data, rows, strict=True)]
        a = np.array([[int(y[f]) for f in flags] for y in obs])
        v = values[key] = a[:, 0]
        calls = sum(int(r.get(key + "_request", 0)) != 0 for r in rows)
        switched = sum(int(r.get(key + "_request", 0)) != 0 and r[key] != r["single"] for r in rows)
        scores = {k: int(q) for k, q in zip(flags, a.sum(0), strict=True)}
        result[key] = dict(
            **scores,
            n=len(rows),
            rate=round(float(v.mean()), 8),
            all_three=int(v.reshape(-1, 3).all(1).sum()),
            reads=calls,
            changed=switched,
            strata={s.item(): int(v[strata == s].sum()) for s in np.unique(strata)},
        )
    pairs = {k: paired(values["active"], values[k]) for k in methods if k != "active"}
    return dict(scores=result, active_minus=pairs)


def run(split, out):
    data = load(out, split)
    if split == "dev":
        lock = freeze(out, data)
        write_json(out / "frozen.json", lock)
    else:
        lock = checked_lock(out)
    print("single", lock["singles"])
    print("active", lock["selected"])
    rows = decisions(data, lock)
    file = out / f"{split}.csv"
    write_records(file, rows)
    result = summary(data, rows)
    write_json(
        file.with_suffix(".json"),
        dict(
            split=split,
            sha256=digest(file),
            bank=digest(out / f"{split}_bank.json"),
            lock=digest(out / "frozen.json"),
            **result,
        ),
    )
    for key, r in result["scores"].items():
        print(key, r["clean"], "reads", r["reads"], "changed", r["changed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--out", default="results/target")
    args = parser.parse_args()
    run(args.split, Path(args.out))
