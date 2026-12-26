"""Replay the two displayed policies and record all bodies at every simulator control step."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..data import digest, save_npz, write_json
from .retrieval import read_records
from .world import PARTITIONS, Trio, layout

STEPS = 106
DIM = 13
UNITS = 2  # half-millimeter display samples, stored as int16


def capture(c):
    rows = np.asarray(c.rows)
    xyz = np.asarray(c.track) - c.pick
    hand = rows[:, :3] - c.pick
    gap = rows[:, 6:8].sum(1)
    values = np.column_stack([hand, gap, xyz.reshape(len(xyz), 9)]) * 1000 * UNITS
    if values.shape != (STEPS, DIM) or np.abs(values).max() > 32767:
        raise ValueError("Invalid capture")
    return np.rint(values).astype("<i2")


def agree(score, row):
    return (
        int(score.clean) == int(row["clean"])
        and int(score.wrong) == int(row["wrong"])
        and int(score.placed) == int(row["placed"])
        and score.reason == row["reason"]
        and abs(score.miss - float(row["miss"])) < 1e-4
        and abs(score.shift - float(row["shift"])) < 1e-4
    )


def _batch(spec):
    result = []
    with Trio() as c:
        for i, commands in spec:
            scene = layout("test", i)
            c.reset_layout(scene)
            cp = c.probe()
            seen = {}
            for j, pair in enumerate(commands):
                for name in dict.fromkeys(pair):
                    r = pair[name]
                    key = float(r["dx"]), float(r["dy"])
                    if key not in seen:
                        c.restore(cp)
                        scores = c.execute(np.array(key) / 1000)
                        seen[key] = (capture(c), scores)
                    arr, scores = seen[key]
                    if not agree(scores[j], r):
                        raise ValueError(f"Trajectory disagrees with branch {r['seed']}/{j}/{name}")
                    result.append((i, j, name, arr))
    return result


def replay(root, workers):
    res = root / "results/target"
    rows = read_records(res / "test.csv")
    obs = read_records(res / "test_branches.csv")
    bank = {(int(r["seed"]), int(r["query"]), r["method"]): r for r in obs}
    start, n = PARTITIONS["test"]
    spec = []
    for i in range(n):
        cmds = []
        for j in range(3):
            row = rows[3 * i + j]
            cmds.append({row[k]: bank[start + i, j, row[k]] for k in ("single", "active")})
        spec.append((i, cmds))
    arrays = []
    index = np.full((n * 3, 2), -1, np.int32)
    batches = [spec[k : k + 20] for k in range(0, n, 20)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for k, batch in enumerate(pool.map(_batch, batches)):
            for i, j, name, arr in batch:
                q = 3 * i + j
                for m, policy in enumerate(("single", "active")):
                    if rows[q][policy] == name:
                        index[q, m] = len(arrays)
                arrays.append(arr)
            if (k + 1) % 10 == 0:
                print("replayed", 20 * (k + 1), "layouts", flush=True)
    if np.any(index < 0):
        raise ValueError("Missing replay")
    poses = np.stack(arrays)
    goals = np.stack([layout("test", i).goal - layout("test", i).center for i in range(n)])
    path = root / "examples/target/walk.npz"
    save_npz(
        path,
        index=index,
        step=np.diff(poses, axis=1, prepend=np.zeros_like(poses[:, :1])),
        goal=np.rint(goals * 1000 * UNITS).astype("<i2"),
    )
    write_json(
        res / "walk.json",
        dict(
            source=digest(res / "test.csv"),
            branches=digest(res / "test_branches.csv"),
            sha256=digest(path),
            traces=len(arrays),
            steps=STEPS,
            unit_mm=1 / UNITS,
            queries=len(index),
            origin="probe proposal at resting cube center height",
            columns=[
                "grip_x",
                "grip_y",
                "grip_z",
                "gap",
                *(f"obj{j}_{k}" for j in range(3) for k in "xyz"),
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    replay(Path("."), args.workers)
