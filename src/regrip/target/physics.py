"""Replay a fixed list of XY actions from each immutable post-probe state."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from .world import PARTITIONS, Trio, layout


def simulate(cell, split, index, trace, xyz, actions):
    t = layout(split, index)
    cell.reset_layout(t)
    fork = cell.probe()
    if not np.allclose(trace, cell.history(), atol=0.001, rtol=0.0) or not np.allclose(
        xyz, cell.fork_xyz, atol=1e-7, rtol=0.0
    ):
        raise ValueError("Fork differs from camera collection")
    outcomes = {}
    answer = []
    for query, group in enumerate(actions):
        for name, mm in group.items():
            key = tuple(np.round(mm, 3))
            if key not in outcomes:
                cell.restore(fork)
                outcomes[key] = cell.execute(np.array(key) / 1000.0)
            r = asdict(outcomes[key][query])
            for k in ("miss", "shift"):
                r[k] = round(r[k], 5)
            for k in ("clean", "placed", "wrong", "disturbed", "lifted"):
                r[k] = int(r[k])
            answer.append(
                dict(
                    seed=t.case.seed,
                    query=query,
                    stratum=t.stratum,
                    method=name,
                    dx=key[0],
                    dy=key[1],
                    **r,
                )
            )
    return answer


def _chunk(args):
    split, batch = args
    items = []
    with Trio() as cell:
        for i, trace, xyz, actions in batch:
            items.extend(simulate(cell, split, i, trace, xyz, actions))
    return items


def evaluate(d, split, proposals, workers=4, start=0):
    n = len(proposals)
    first, count = PARTITIONS[split]
    if (
        n == 0
        or workers < 1
        or start < 0
        or n + start > count
        or any(len(p) != 3 for p in proposals)
    ):
        raise ValueError("Bad evaluation range or missing queries")
    if not np.array_equal(d["seed"][start : start + n], np.arange(start, start + n) + first):
        raise ValueError("Data and actions use different partitions")
    inputs = [(i, d["trace"][i], d["xyz"][i], a) for i, a in enumerate(proposals, start=start)]
    spec = [(split, inputs[j : j + 20]) for j in range(0, n, 20)]
    if workers == 1:
        return [item for part in spec for item in _chunk(part)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for j, chunk in enumerate(pool.map(_chunk, spec), start=1):
            rows.extend(chunk)
            if j % 5 == 0 or j == len(spec):
                print(split, min(j * 20, n), "/", n, "layouts completed", flush=True)
    return rows
