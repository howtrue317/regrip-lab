"""Two consecutive color instructions and placements. No reset or score feedback between picks."""

import argparse
import colorsys
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import mujoco as mj
import numpy as np

from ..data import digest, write_json
from ..protocol import HOLD, MAX_STILL, RADIUS, Case
from ..vision import Camera
from .retrieval import read_records, write_records
from .router import VIEWS, alternative, decide
from .world import SHIFT_LIMIT, Layout, Trio

SETS = {"smoke": (8_040_000, 24), "dev": (8_050_000, 120), "test": (8_060_000, 480)}
MODES = ("front", "side", "active", "risk", "always", "escalate")
ORDERS = tuple(permutations(range(3), 2))


@dataclass(frozen=True)
class Mission:
    layout: Layout
    order: tuple
    second: np.ndarray
    screen: int


def mission(split, i):
    start, n = SETS[split]
    if not 0 <= i < n:
        raise ValueError("Mission out of bounds")
    seed = start + i
    rng = np.random.default_rng([seed, 6191])
    order = ORDERS[i // 4 % 6]
    angle = VIEWS[i % 4]
    center = np.array([1.30, 0.675]) + rng.uniform(-0.02, 0.02, 2)
    first = center + [-0.083, 0.213]
    second = center + [0.083, 0.213]
    theta = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(3) / 3 + rng.uniform(-0.09, 0.09, 3)
    uv = np.column_stack([np.cos(theta), np.sin(theta)])
    xy = center + rng.uniform(0.065, 0.086, (3, 1)) * uv
    near = bool((i // 24 + i // 4 + i % 4) % 2)
    step = rng.uniform(0.024, 0.050) if near else rng.uniform(0.22, 0.37)
    hue = rng.random() + np.array([0.0, step, rng.uniform(0.49, 0.70)])
    colors = [
        colorsys.hsv_to_rgb(h % 1, rng.uniform(0.58, 0.98), rng.uniform(0.63, 1.0))
        for h in rng.permutation(hue)
    ]
    chips = np.rint(np.array(colors) * 255).astype(np.uint8)
    case = Case(
        seed,
        "chain_" + split,
        "open",
        (0.0, 0.0),
        float(rng.uniform(0.052, 0.065)),
        float(rng.uniform(0.45, 1.05)),
        float(rng.uniform(-18, 18)),
        float(rng.uniform(5, 18)),
        tuple(chips[0] / 255),
        float(rng.uniform(0.67, 1.18)),
    )
    t = Layout(
        case, chips, xy[rng.permutation(3)], center, first, float(rng.uniform(-0.055, 0.055)), near
    )
    return Mission(t, order, second, angle)


def setup(cell, m):
    cell.reset_layout(m.layout)
    shield = cell.model.body("shield")
    a = np.deg2rad(m.screen)
    x, y = m.layout.screen, -0.159
    shield.pos[:] = cell.pick + [
        x * np.cos(a) - y * np.sin(a),
        x * np.sin(a) + y * np.cos(a),
        0.074,
    ]
    shield.quat[:] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
    mj.mj_forward(cell.model, cell.data)
    if not np.allclose(cell.data.body("shield").xquat, shield.quat):
        raise ValueError("Screen orientation failed to update")


def move_goal(cell, goal):
    cell.goal = np.r_[goal, cell.table]
    cell.env.goal = cell.goal.copy()
    cell.model.site("target0").pos[:] = cell.goal - [0, 0, 0.024] - cell.data.body("floor0").xpos
    mj.mj_forward(cell.model, cell.data)
    cell.obs = cell.env._get_obs()["observation"].copy()


def infer_step(policy, mode, read):
    """Only acquired images (via read) and the public controller are visible here."""
    if mode not in MODES:
        raise ValueError("Unknown ordered-pick mode")
    if mode == "side":
        return read(2)
    primary = read(0)
    if mode == "front":
        return primary
    rule = policy.risk_rule if mode in ("risk", "escalate") else policy.rule
    if mode == "always":
        rule = {**rule, "gate": "always"}
    pair = decide(primary, read, **rule)
    selected = pair.chosen
    if mode == "escalate" and pair.extra is not None and selected.risk > rule["cut"]:
        idx = alternative(selected, "near", rule["center"])
        extra = read(idx)
        if extra.risk < selected.risk:
            selected = extra
    return selected


def end_check(track, goals, order, height):
    end = track[-HOLD:, list(order)]
    residual = np.linalg.norm(end - goals, axis=-1)
    retained = bool(
        (residual <= RADIUS).all()
        and np.linalg.norm(np.diff(end, axis=0), axis=-1).max() < MAX_STILL
    )
    other = 3 - sum(order)
    shift = np.linalg.norm(track[:, other, :2] - track[0, other, :2], axis=1).max()
    safe = bool(shift <= SHIFT_LIMIT and track[:, other, 2].max() <= height + 0.05)
    return retained, safe, float(1000 * shift), float(1000 * residual.max())


def rollout(cell, cam, policy, m, mode, show=None):
    setup(cell, m)
    start = cell.poses()
    first_goal = cell.goal.copy()
    row = dict(
        seed=m.layout.case.seed,
        mode=mode,
        screen=m.screen,
        near=int(m.layout.near),
        first=m.order[0],
        second=m.order[1],
    )
    if show is not None:
        cell.capture = show.frame
    for stage, j in enumerate(m.order, 1):
        if stage == 2:
            move_goal(cell, m.second)
        chip = m.layout.colors[j]
        if show is not None:
            show.start(stage, j, chip)
        fork = cell.probe()
        if stage == 1:
            row["fork"] = hashlib.sha256(fork.state.tobytes()).hexdigest()
        trace = cell.history()
        calls = []

        def read(k):
            if k in calls:
                raise ValueError("Duplicate sensor call")
            a = VIEWS[k]
            rgb = cam.observe(cell, azimuth_offset=a)
            cue, mask = policy.inspect(rgb, chip, cell.case.yaw, cell.case.pitch, trace, angle=a)
            calls.append(k)
            if show is not None:
                show.sense(rgb, mask, cue)
            return cue

        cue = infer_step(policy, mode, read)
        if show is not None:
            show.choose(cue)
        offset = cue.position(policy.rule["center"])
        r = cell.execute(offset * 0.001)[j]
        row.update(
            {
                f"{k}{stage}": v
                for k, v in dict(
                    chip=chip.tobytes().hex(),
                    views="-".join(map(str, calls)),
                    selected=cue.view,
                    support=cue.support,
                    risk=cue.risk,
                    dx=offset[0],
                    dy=offset[1],
                    clean=int(r.clean),
                    placed=int(r.placed),
                    wrong=int(r.wrong),
                    shift=round(r.shift, 5),
                    miss=round(r.miss, 5),
                    reason=r.reason,
                ).items()
            }
        )
    cell.capture = None
    xyz = np.stack([start, *cell.track])
    retained, safe, shift, err = end_check(
        xyz, np.stack([first_goal, cell.goal]), m.order, cell.table
    )
    row.update(
        retained=int(retained),
        safe=int(safe),
        neighbor_mm=round(shift, 5),
        max_goal_mm=round(err, 5),
        reads=sum(row[k].count("-") for k in ("views1", "views2")),
        steps=cell.steps,
        ok=int(retained and safe and row["clean1"] and row["clean2"]),
    )
    return row


def _worker(spec):
    from ..learning import configure
    from .policy import TargetPolicy

    split, indices = spec
    configure(0)
    policy = TargetPolicy()
    rows = []
    with Trio() as c, Camera(c) as cam:
        for i in indices:
            item = mission(split, int(i))
            batch = [rollout(c, cam, policy, item, mode) for mode in MODES]
            if len({r["fork"] for r in batch}) != 1:
                raise ValueError("Mismatched initial checkpoints")
            rows.extend(batch)
            if len(rows) % (len(MODES) * 20) == 0:
                print(split, "finished mission", item.layout.case.seed, flush=True)
    return rows


def metrics(rows):
    n = len(rows) // len(MODES)
    outcomes = {}
    stats = {}
    for name in MODES:
        group = [r for r in rows if r["mode"] == name]
        outcomes[name] = np.array([int(r["ok"]) for r in group])
        stats[name] = dict(
            n=n,
            **{
                k: sum(int(r[k]) for r in group)
                for k in ("ok", "clean1", "clean2", "wrong1", "wrong2", "safe", "retained", "reads")
            },
            by_screen={
                str(a): sum(int(r["ok"]) for r in group if int(r["screen"]) == a) for a in VIEWS
            },
        )
    for name in MODES:
        diff = outcomes[name] - outcomes["front"]
        rng = np.random.default_rng(546259)
        # Every 24 missions repeat the full order × screen design.
        means = np.zeros(4000)
        for j in range(24):
            a = diff[j::24]
            means += a[rng.integers(len(a), size=(4000, len(a)))].sum(1)
        ci = np.quantile(means / n * 100, [0.025, 0.975])
        stats[name]["vs_front"] = dict(
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            delta_pp=round(float(diff.mean() * 100), 4),
            ci_pp=np.round(ci, 4).tolist(),
        )
    return stats


def lock(out, stats):
    candidate = max(
        ("active", "risk", "escalate"), key=lambda k: stats[k]["ok"] - 0.04 * stats[k]["reads"]
    )
    return dict(
        mode=candidate,
        source=digest(__file__),
        dev=digest(out / "dev.csv"),
        policy=digest(out.parent / "frozen.json"),
    )


def run(split, out, workers):
    n = SETS[split][1]
    if not 1 <= workers <= min(8, n):
        raise ValueError("Expected 1 to 8 workers")
    if split == "test":
        frozen = json.loads((out / "frozen.json").read_text())
        if frozen != lock(out, metrics(read_records(out / "dev.csv"))):
            raise ValueError("Invalid ordered-task lock")
    inputs = [(split, group) for group in np.array_split(np.arange(n), workers)]
    if workers == 1:
        rows = _worker(inputs[0])
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            rows = [row for chunk in pool.map(_worker, inputs) for row in chunk]
    path = out / f"{split}.csv"
    write_records(path, rows)
    scores = metrics(rows)
    if split == "dev":
        write_json(out / "frozen.json", lock(out, scores))
    write_json(path.with_suffix(".json"), dict(split=split, sha256=digest(path), scores=scores))
    for name, g in scores.items():
        print(name, g["ok"], "/", n, "extra", g["reads"], g["by_screen"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SETS)
    parser.add_argument("--out", default="results/target/chain")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.split, Path(args.out), args.workers)
