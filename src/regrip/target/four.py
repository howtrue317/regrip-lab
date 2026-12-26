"""Compare sensor acquisition plans without fitting on four-block masks or actions."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from ..data import digest, save_npz, write_json
from ..vision import Camera
from .quartet import SETS, WIDTHS, Quartet, problem
from .retrieval import read_records, write_records
from .router import VIEWS, Cue, alternative

COST = 0.04
BASE = dict(gate="support", next_view="back", limit=2)
GRID = [
    dict(gate=g, next_view=a, limit=m)
    for g, a, m in product(("support", "risk", "either"), ("back", "near"), (2, 3))
]
# Development round two. A confident area alone missed fragmented regions.
GRID.extend(
    dict(gate="guard", next_view="back", limit=m, risk_cut=r, far=f)
    for r in (6, 10, 15, 25, 40)
    for m, f in ((2, False), (3, False), (3, True))
)
STATIC = ("front", "back", "right", "left")
CONTROL = {
    "pair": dict(gate="all", next_view="back", limit=2),
    "sweep": dict(gate="all", next_view="back", limit=4),
}


def select(get, *, gate, next_view, limit, risk_cut=3.0, far=False):
    """Each subsequent observation is conditional on all evidence acquired so far."""

    def weak(c):
        if gate == "all":
            return True
        if gate in ("either", "guard"):
            return c.risk > risk_cut or c.support < 55
        return (c.risk > 3) if gate == "risk" else (c.support < 55)

    first = get(0)
    seen = [first]
    if weak(first) and limit >= 2:
        view = alternative(first, next_view, "raw")
        second = get(view)
        seen.append(second)
        if limit >= 3 and weak(second):
            best = min(seen, key=lambda c: c.risk)
            side = alternative(best, "near", "raw") if view == 1 else 1
            if far and view == 1:
                side = 5 - side
            seen.append(get(side))
            if limit == 4 and weak(seen[-1]):
                seen.append(get(next(k for k in range(4) if k not in {c.view for c in seen})))
    return min(seen, key=lambda c: c.risk).view, "-".join(str(c.view) for c in seen)


def worker(args):
    from ..learning import configure
    from .policy import TargetPolicy

    configure(0)
    policy = TargetPolicy()
    split, indices = args
    records = []
    images = []
    with Quartet() as cell, Camera(cell) as cam:
        for i in indices:
            t, sides, shifts = problem(split, int(i))
            cell.setup(t, sides, shifts)
            fork = cell.probe()
            trace = cell.history()
            rgb = np.stack([cam.observe(cell, azimuth_offset=a) for a in VIEWS])
            images.append(rgb)
            for j in range(4):
                row = dict(
                    seed=t.case.seed,
                    query=j,
                    width=WIDTHS[j],
                    chip=t.colors[j].tobytes().hex(),
                    screen_a=sides[0],
                    screen_b=sides[1],
                    near=int(t.near),
                )
                poses = []
                for k, a in enumerate(VIEWS):
                    cue, _ = policy.inspect(
                        rgb[k], t.colors[j], t.case.yaw, t.case.pitch, trace, angle=a
                    )
                    row[f"n{k}"] = cue.support
                    row[f"risk{k}"] = cue.risk
                    poses.append(cue.raw)
                poses.append(np.round((cell.fork_xyz[j, :2] - cell.pick[:2]) * 1000, 3))
                for k, mm in enumerate(poses):
                    cell.restore(fork)
                    score = cell.execute(mm / 1000)[j]
                    for field, value in dict(
                        dx=mm[0],
                        dy=mm[1],
                        ok=int(score.clean),
                        placed=int(score.placed),
                        wrong=int(score.wrong),
                        lifted=int(score.lifted),
                        shift=round(score.shift, 5),
                        miss=round(score.miss, 5),
                        reason=score.reason,
                    ).items():
                        row[field + str(k)] = value
                records.append(row)
            if len(images) % 20 == 0:
                print(split, t.case.seed, "done", flush=True)
    return records, np.stack(images)


def unpack(r):
    return tuple(
        Cue(
            k,
            np.array([float(r[f"dx{k}"]), float(r[f"dy{k}"])]),
            np.zeros(2),
            int(r[f"n{k}"]),
            float(r[f"risk{k}"]),
        )
        for k in range(4)
    )


def evaluate(rows, rule):
    calls = third = success = 0
    for row in rows:
        cues = unpack(row)
        view, path = select(cues.__getitem__, **rule)
        reads = path.count("-")
        calls += reads
        third += int(reads == 2)
        success += int(row[f"ok{view}"])
    return dict(
        **rule, clean=success, reads=calls, third=third, utility=round(success - COST * calls, 5)
    )


def freeze(out, rows):
    grid = [evaluate(rows, g) for g in GRID]
    picked = max(grid, key=lambda r: (r["utility"], -r["reads"]))
    return dict(
        grid=grid,
        selected={
            k: picked[k] for k in ("gate", "next_view", "limit", "risk_cut", "far") if k in picked
        },
        cost=COST,
        source=digest(__file__),
        world=digest(Path(__file__).with_name("quartet.py")),
        policy=digest(out.parent / "frozen.json"),
        dev=digest(out / "dev.csv"),
    )


def plans(rows, rule):
    policies = {"original": BASE, **CONTROL, "revised": rule}
    records = []
    for r in rows:
        line = dict(seed=r["seed"], query=r["query"])
        cues = unpack(r)
        for name, plan in policies.items():
            view, path = select(cues.__getitem__, **plan)
            line[name] = view
            line[name + "_path"] = path
        records.append(line)
    return records


def metrics(rows, choices):
    scores = {}
    ok = {}
    for name in (*STATIC, "oracle", "pair", "sweep", "original", "revised"):
        actions = []
        reads = third = 0
        for q in choices:
            if name in STATIC:
                k = STATIC.index(name)
            elif name == "oracle":
                k = 4
            else:
                k = q[name]
                cost = q[name + "_path"].count("-")
                reads += cost
                third += int(cost >= 2)
            actions.append(k)

        def col(prefix):
            return np.asarray(
                [float(r[prefix + str(k)]) for r, k in zip(rows, actions, strict=True)]
            )

        clean = ok[name] = col("ok").astype(int)
        scores[name] = dict(
            clean=int(clean.sum()),
            placed=int(col("placed").sum()),
            disturbed=int((col("shift") > 20).sum()),
            wrong=int(col("wrong").sum()),
            all_four=int(clean.reshape(-1, 4).all(1).sum()),
            reads=reads,
            third=third,
            per_width=clean.reshape(-1, 4).sum(0).tolist(),
            utility=round(clean.sum().item() - COST * reads, 5),
        )
    delta = ok["revised"] - ok["original"]
    avg = delta.reshape(-1, 4).mean(1)
    rng = np.random.default_rng(73451)
    draws = np.zeros(4000)
    for j in range(12):
        group = avg[j::12]
        draws += group[rng.integers(len(group), size=(len(draws), len(group)))].sum(1)
    return dict(
        n=len(rows),
        scores=scores,
        revised_minus_original=dict(
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            delta_pp=round(float(100 * delta.mean()), 4),
            ci_pp=np.quantile(draws * 100 / len(avg), [0.025, 0.975]).round(4).tolist(),
        ),
    )


def run(out, split, workers):
    start, n = SETS[split]
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1–8 workers")
    frozen = out / "frozen.json"
    if split == "test":
        config = json.loads(frozen.read_text())
        if config != freeze(out, read_records(out / "dev.csv")):
            raise ValueError("Bad transfer rule")
    specs = [(split, a) for a in np.array_split(np.arange(n), workers)]
    if workers == 1:
        batches = [worker(specs[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            batches = list(pool.map(worker, specs))
    file = out / f"{split}.csv"
    frames = out / f"{split}_rgb.npz"
    trace = out / f"{split}_decisions.csv"
    save_npz(frames, rgb=np.concatenate([x for _, x in batches]), seed=np.arange(start, start + n))
    rows = [r for batch, _ in batches for r in batch]
    write_records(file, rows)
    if split == "smoke":
        config = dict(selected=BASE)
    if split == "dev":
        config = freeze(out, rows)
        write_json(frozen, config)
    print("Selected", config["selected"])
    choices = plans(rows, config["selected"])
    write_records(trace, choices)
    report = metrics(rows, choices)
    write_json(
        file.with_suffix(".json"),
        dict(
            split=split, sha256=digest(file), cameras=digest(frames), paths=digest(trace), **report
        ),
    )
    for name, s in report["scores"].items():
        print(name, s["clean"], s["reads"], s["third"], s["per_width"])
    print(report["revised_minus_original"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SETS)
    p.add_argument("--out", default="results/target/four")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(Path(args.out), args.split, args.workers)
