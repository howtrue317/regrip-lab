"""Second retrieval study. Select on three inspected datasets and transfer once to HB."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from ..data import digest, write_json
from .retrieval import READ_COST, read_records, source_hashes

PILOTS = ("lmo", "ycbv", "hope_val")
FLOORS = (0.0, 0.50, 0.55, 0.575, 0.60, 0.625, 0.65)
HYSTERESIS = (0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030)


def decide(first, gap, inspect, *, floor, delta):
    """Call inspect only after the first frame qualifies. No true IDs on this path."""
    request = gap < 0.05 or first < floor
    return request, request and inspect() > first + delta


def stats(records, floor, delta):
    valid = [r for r in records if r["reference"] != "unavailable"]
    x = np.array(
        [
            [float(r["ensemble_" + k]) for k in ("score1", "gap1", "score2", "id1", "id2")]
            + [int(r["target"])]
            for r in valid
        ]
    )
    first, gap, second, id1, id2, gold = x.T
    request = (gap < 0.05) | (first < floor)
    switch = request & (second > first + delta)
    single = id1 == gold
    old = np.where((gap < 0.05) & (second > first), id2, id1) == gold
    revised = np.where(switch, id2, id1) == gold
    return dict(
        n=len(valid),
        correct=int(revised.sum()),
        reads=int(request.sum()),
        switches=int(switch.sum()),
        rescued=int((revised & ~single).sum()),
        regressed=int((~revised & single).sum()),
        vs_pilot_wins=int((revised & ~old).sum()),
        vs_pilot_losses=int((~revised & old).sum()),
    )


def freeze(folder):
    data = {k: read_records(folder / f"{k}.csv") for k in PILOTS}
    grid = []
    for floor, delta in product(FLOORS, HYSTERESIS):
        values = {k: stats(records, floor, delta) for k, records in data.items()}
        utility = np.mean(
            [(r["correct"] - READ_COST * r["reads"]) / r["n"] for r in values.values()]
        )
        grid.append(dict(floor=floor, delta=delta, utility=round(float(utility), 8), scores=values))
    win = max(grid, key=lambda r: (r["utility"], -sum(s["reads"] for s in r["scores"].values())))
    return dict(
        selected=win,
        grid=grid,
        first_gap=0.05,
        cost=READ_COST,
        source={**source_hashes(), "revisit.py": digest(__file__)},
        inputs={k: digest(folder / f"{k}.csv") for k in PILOTS},
    )


def followup(folder, mode):
    frozen = folder / "revisit.json"
    lock = freeze(folder)
    if mode == "freeze":
        write_json(frozen, lock)
        print(lock["selected"])
        return
    if lock != json.loads(frozen.read_text()):
        raise ValueError("Expected a verified, frozen transfer rule")
    params = {key: lock["selected"][key] for key in ("floor", "delta")}
    rows = read_records(folder / "hb.csv")
    scores = stats(rows, **params)
    scenes = sorted({r["scene"] for r in rows}, key=int)
    result = dict(
        selected=params,
        source=digest(frozen),
        rows=digest(folder / "hb.csv"),
        scores=scores,
        by_scene={s: stats([r for r in rows if r["scene"] == s], **params) for s in scenes},
    )
    write_json(folder / "transfer.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "test"))
    parser.add_argument("--out", default="results/target/bop")
    args = parser.parse_args()
    followup(Path(args.out), args.mode)
