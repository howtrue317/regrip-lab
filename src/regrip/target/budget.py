"""Post-hoc controls that spend identical sensor budgets on the archived branches."""

import json
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from . import confidence, four
from .retrieval import read_records, write_records

DRAWS, SEED = 4000, 8083


def setup_four(out):
    folder = out / "four"
    rows = read_records(folder / "test.csv")
    locked = json.loads((folder / "frozen.json").read_text())["selected"]
    components = dict(
        original=four.BASE,
        guard_pair={**locked, "limit": 2},
        support_far={**four.BASE, "limit": 3, "far": True},
        guard_near={**locked, "far": False},
        revised=locked,
    )
    reports = {k: four.evaluate(rows, rule) for k, rule in components.items()}
    second, third = [], []
    first = np.array([int(r["ok0"]) for r in rows])
    pair, triple = [], []
    for r in rows:
        views = four.unpack(r)
        # Decide which side to acquire before accessing either side's ranking score.
        k = min((0, 1), key=lambda j: views[j].risk)
        side = 5 - four.alternative(views[k], "near", "raw")
        used = side if views[side].risk < views[k].risk else k
        pair.append(int(r[f"ok{k}"]))
        triple.append(int(r[f"ok{used}"]))
        _, path = four.select(views.__getitem__, **locked)
        second.append("-" in path)
        third.append(path.count("-") == 2)
    second, third = np.array(second), np.array(third)
    old = np.array([int(r["n0"]) < 55 for r in rows])
    add2 = np.array(pair) - first
    add3 = np.array(triple) - pair

    def total(mask, extra):
        return int(first.sum() + add2[mask].sum() + add3[extra].sum())

    if (
        np.any(old & ~second)
        or np.any(third & ~second)
        or total(second, third) != reports["revised"]["clean"]
        or total(second, []) != reports["guard_pair"]["clean"]
        or total(old, []) != reports["original"]["clean"]
        or int(second.sum() + third.sum()) != reports["revised"]["reads"]
    ):
        raise ValueError("Counterfactual paths disagree with the acquisition policy")
    return reports, first, add2, add3, old, second, int(third.sum())


def control_primary(out):
    rows = read_records(out / "test.csv")
    scores = json.loads((out / "test.json").read_text())["scores"]
    results = {
        (r["seed"], r["query"], r["method"]): int(r["clean"])
        for r in read_records(out / "test_branches.csv")
    }

    def hits(k):
        return np.array([results[r["seed"], r["query"], r[k]] for r in rows])

    return hits("single"), hits("always") - hits("single"), scores["active"]


def control_industrial(out):
    folder = out / "point"
    locked = json.loads((folder / "confidence.json").read_text())
    rows = [r for r in read_records(folder / "tless.csv") if r["ref"] != "unavailable"]
    x, y = confidence.arrays(rows)
    params = locked["selected"]
    p, gold = confidence.pick(confidence.predict(locked["model"], x), y, params["mode"])
    _, swap = confidence.route(p, 1.01, params["margin"])
    contrast = (gold[:, 1] - gold[:, 0]) * swap
    scores = json.loads((folder / "tless.json").read_text())["scores"]
    if (gold[:, 0] + contrast).sum() != scores["always"]["hits"]:
        raise ValueError("T-LESS switching rule changed")
    return gold[:, 0], contrast, scores["active"]


def summarize(values, exact, observed, budget):
    a = np.asarray(values)
    return dict(
        reads=budget,
        selected=observed,
        expectation=round(float(exact), 5),
        observed_minus_expected=round(float(observed - exact), 5),
        mean=round(float(a.mean()), 5),
        minimum=int(a.min()),
        maximum=int(a.max()),
        central_95=np.quantile(a, [0.025, 0.975], method="inverted_cdf").tolist(),
        at_least_selected=int((a >= observed).sum()),
    )


def compute(out):
    reports, first, add2, add3, old, second, n3 = setup_four(out)
    base, n2 = int(first.sum()), int(second.sum())
    orig = np.flatnonzero(old)
    other = np.flatnonzero(~old)
    actual = np.flatnonzero(second)
    p2 = {
        "uniform": np.full(len(first), n2 / len(first)),
        "keep_original": np.where(old, 1.0, (n2 - len(orig)) / len(other)),
        "keep_revised_second": second.astype(float),
    }
    rng = np.random.default_rng(SEED)
    draws = [dict(draw=i) for i in range(DRAWS)]
    records = {}
    for mode, prob in p2.items():
        expected = base + prob @ add2 + (n3 / n2) * (prob @ add3)
        for r in draws:
            if mode == "uniform":
                pair = rng.permutation(len(first))[:n2]
            elif mode == "keep_original":
                pair = np.concatenate([orig, rng.permutation(other)[: n2 - len(orig)]])
            else:
                pair = actual
            third = rng.permutation(pair)[:n3]
            r[mode] = base + int(add2[pair].sum() + add3[third].sum())
        records[mode] = summarize(
            [r[mode] for r in draws], expected, reports["revised"]["clean"], n2 + n3
        )
    for name, case, metric in (
        ("three", control_primary, "clean"),
        ("tless", control_industrial, "hits"),
    ):
        start, delta, observed = case(out)
        total = int(start.sum())
        k = observed["reads"]
        for r in draws:
            indices = rng.permutation(len(start))[:k]
            r[name] = total + int(delta[indices].sum())
        records[name] = summarize(
            [r[name] for r in draws], total + k * delta.mean(), observed[metric], k
        )
    return dict(
        seed=SEED,
        draws=DRAWS,
        source=digest(__file__),
        four_object_components=reports,
        random_allocations=records,
        inputs={
            path: digest(out / path)
            for path in (
                "test.csv",
                "test_branches.csv",
                "test.json",
                "four/test.csv",
                "four/frozen.json",
                "point/tless.csv",
                "point/tless.json",
                "point/confidence.json",
            )
        },
    ), draws


def run(out=Path("results/target")):
    report, draws = compute(out)
    write_records(out / "budget.csv", draws)
    write_json(out / "budget.json", dict(**report, sha256=digest(out / "budget.csv")))
    for k, v in report["four_object_components"].items():
        print(k, v["clean"], v["reads"])
    for k, v in report["random_allocations"].items():
        print(k, v)


if __name__ == "__main__":
    run()
