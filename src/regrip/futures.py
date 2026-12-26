"""Regenerate future labels from the six saved branches without a renderer."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import digest, read_split, save_npz
from .protocol import ACTIONS, STEPS_PROBE, VERSION, make_case

HORIZONS = (5, 15, 30, 36)
CHANNELS = ("dx_mm", "dy_mm", "dz_mm", "gap_mm")
PARTITIONS = ("train", "val", "test", "shift")


def future_labels(cell, cp):
    """Return only privileged supervision. The goal is a separate command input."""
    targets = []
    hits = []
    for i in range(len(ACTIONS)):
        cell.restore(cp)
        hits.append(int(cell.finish(i).success))
        rows = np.asarray(cell.rows)[cp.steps + np.asarray(HORIZONS) - 1]
        travel = rows[:, 3:6] - cp.observation[3:6]
        gap = rows[:, 6:8].sum(axis=1)
        targets.append(np.column_stack([travel, gap]) * 1000)
    return np.asarray(targets, dtype=np.float32), np.asarray(hits)


def _chunk(job):
    from .sim import Cell

    split, start, stop = job
    states = []
    with Cell() as cell:
        for i in range(start, stop):
            cell.reset(make_case(split, i))
            cp = cell.probe()
            if cp.steps != STEPS_PROBE:
                raise ValueError("Unexpected decision time")
            trace = cell.history()
            goal = ((cell.goal[:2] - cell.pick[:2]) * 1000).astype(np.float32)
            y, hits = future_labels(cell, cp)
            states.append((trace, goal, y, hits))
    return states


def generate(data, out, workers=1):
    """Export labels only after checking agreement with the original dynamics."""
    if workers < 1:
        raise ValueError("Use at least one worker")
    for split in PARTITIONS:
        d = read_split(data, split)
        n = len(d["seed"])
        jobs = [(split, i, min(i + 60, n)) for i in range(0, n, 60)]
        if workers == 1:
            batches = list(map(_chunk, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
                batches = list(ex.map(_chunk, jobs))
        trace, goal, y, hits = map(np.stack, zip(*(row for batch in batches for row in batch)))
        if not np.allclose(trace, d["trace"], atol=1e-4, rtol=0) or not np.array_equal(
            hits, d["outcomes"]
        ):
            raise ValueError("Physics mismatch. Regenerate scenes with the current simulator.")
        save_npz(
            Path(out) / f"{split}.npz",
            version=VERSION,
            split=split,
            source=digest(Path(data) / f"{split}.npz"),
            actions=ACTIONS,
            horizons=HORIZONS,
            channels=CHANNELS,
            seed=d["seed"],
            goal_xy_mm=goal,
            target=y,
        )
        print(f"{split}: {n} states, {n * len(ACTIONS)} matched trajectories", flush=True)


def read_targets(data, folder, split, seeds):
    if split not in PARTITIONS:
        raise ValueError("Invalid dynamics partition")
    with np.load(Path(folder) / f"{split}.npz", allow_pickle=False) as z:
        if (
            int(z["version"]) != VERSION
            or str(z["split"]) != split
            or str(z["source"]) != digest(Path(data) / f"{split}.npz")
            or tuple(z["actions"]) != ACTIONS
            or tuple(z["horizons"]) != HORIZONS
            or tuple(z["channels"]) != CHANNELS
            or not np.array_equal(z["seed"], seeds)
        ):
            raise ValueError("Future labels do not match the decision inputs")
        y, goal = z["target"], z["goal_xy_mm"]
    if (
        y.shape != (len(seeds), len(ACTIONS), len(HORIZONS), len(CHANNELS))
        or goal.shape != (len(seeds), 2)
        or not np.isfinite(y).all()
        or not np.isfinite(goal).all()
    ):
        raise ValueError("Invalid target tensor")
    return goal, y
