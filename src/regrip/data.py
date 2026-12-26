"""Generate immutable paired examples. Keep one partition per file."""

import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .protocol import (
    ACTIONS,
    COUNTS,
    GROUPS,
    HISTORY,
    OBS_CHANNELS,
    PIXELS,
    SPLITS,
    VERSION,
    make_case,
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_npz(path, **fields):
    """Atomically replace the destination, never use pickle."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    scratch = path.with_suffix(".tmp.npz")
    np.savez_compressed(scratch, **fields)
    scratch.replace(path)


def collect_case(cell, cam, split, i):
    case = make_case(split, i)
    cell.reset(case)
    cp = cell.probe()
    rgb = cam.observe(cell)
    trace = cell.history()
    results = []
    for a in range(len(ACTIONS)):
        cell.restore(cp)
        results.append(cell.finish(a))
    return dict(
        seed=case.seed,
        group=case.group,
        rgb=rgb,
        trace=trace,
        outcomes=[int(r.success) for r in results],
        miss_mm=[round(r.distance_mm, 3) for r in results],
        steps=[r.steps for r in results],
        fail=[r.failure for r in results],
        path_m=[round(r.path_m, 4) for r in results],
    )


def _chunk(spec):
    from .sim import Cell
    from .vision import Camera

    split, start, stop = spec
    with Cell() as cell, Camera(cell) as cam:
        return [collect_case(cell, cam, split, i) for i in range(start, stop)]


def validate(data, split):
    if split not in SPLITS or str(data["split"]) != split or int(data["version"]) != VERSION:
        raise ValueError("Wrong partition or dataset protocol")
    if tuple(data["actions"]) != ACTIONS:
        raise ValueError("Incompatible action order")
    n = len(data["seed"])
    if not 0 < n <= 100_000 or not np.array_equal(data["seed"], np.arange(n) + SPLITS[split]):
        raise ValueError("Invalid or repeated episode keys")
    shapes = {
        "group": (n,),
        "rgb": (n, PIXELS, PIXELS, 3),
        "trace": (n, HISTORY, len(OBS_CHANNELS)),
        **{key: (n, len(ACTIONS)) for key in ["outcomes", "steps", "fail", "miss_mm", "path_m"]},
    }
    for k, shape in shapes.items():
        if data[k].shape != shape:
            raise ValueError(f"Invalid {k} shape")
        if data[k].dtype.kind not in "US" and not np.isfinite(data[k]).all():
            raise ValueError(f"Non-finite {k}")
    if data["rgb"].dtype != np.uint8 or not np.isin(data["outcomes"], [0, 1]).all():
        raise ValueError("Invalid camera format or labels")
    if not np.array_equal(data["group"], np.resize(GROUPS, n)):
        raise ValueError("Unexpected scene strata")
    if not np.array_equal(data["outcomes"], data["fail"] == "ok"):
        raise ValueError("Inconsistent failure tags")


def read_split(folder, split):
    path = Path(folder) / f"{split}.npz"
    with np.load(path, allow_pickle=False) as f:
        result = dict(f)
    validate(result, split)
    return result


def collect(folder, split, n=None, workers=1):
    n = COUNTS[split] if n is None else n
    if not 0 < n <= 100_000 or workers < 1:
        raise ValueError("Use 1..100000 scenes and at least one worker")
    started = time.perf_counter()
    jobs = [(split, i, min(i + 96, n)) for i in range(0, n, 96)]
    rows = []

    def gather(batches):
        for batch in batches:
            rows.extend(batch)
            print(
                f"{split}: {len(rows)}/{n} scenes, {time.perf_counter() - started:.1f}s", flush=True
            )

    if workers == 1 or len(jobs) == 1:
        gather(map(_chunk, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            gather(ex.map(_chunk, jobs))
    fields = {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
    fields.update(version=VERSION, split=split, actions=ACTIONS)
    validate(fields, split)
    path = Path(folder) / f"{split}.npz"
    save_npz(path, **fields)
    write_json(
        path.with_suffix(".json"),
        dict(
            version=VERSION,
            split=split,
            scenes=n,
            branches=n * len(ACTIONS),
            sha256=digest(path),
            packages={
                p: importlib.metadata.version(p)
                for p in ("mujoco", "gymnasium", "gymnasium-robotics", "numpy")
            },
        ),
    )
