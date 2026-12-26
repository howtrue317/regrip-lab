"""Collect one immutable set of camera readings per layout, including offline labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..data import digest, save_npz, write_json
from ..vision import Camera
from .world import PARTITIONS, VIEWS, Trio, layout


def collect(split, root):
    samples = []
    with Trio() as cell, Camera(cell) as cam:
        for i in range(PARTITIONS[split][1]):
            t = layout(split, i)
            cell.reset_layout(t)
            cell.probe()
            x = np.stack([cam.observe(cell, azimuth_offset=a) for a in VIEWS])
            y = np.stack([cell.labels(cam, a) for a in VIEWS])
            samples.append(
                dict(
                    seed=t.case.seed,
                    trace=cell.history(),
                    yaw=t.case.yaw,
                    pitch=t.case.pitch,
                    swatches=t.colors,
                    rgb=x,
                    labels=y,
                    xyz=cell.fork_xyz,
                    pick=cell.pick,
                )
            )
            if (i + 1) % 100 == 0:
                print(split, i + 1, flush=True)
    path = Path(root) / "obs" / f"{split}.npz"
    save_npz(path, **{k: np.stack([r[k] for r in samples]) for k in samples[0]})
    write_json(
        path.with_suffix(".json"),
        dict(split=split, views=VIEWS, layouts=len(samples), sha256=digest(path)),
    )


def load(split, root):
    p = Path(root) / "obs" / f"{split}.npz"
    meta = json.loads(p.with_suffix(".json").read_text())
    start, n = PARTITIONS[split]
    if (meta["split"], meta["layouts"], tuple(meta["views"]), meta["sha256"]) != (
        split,
        n,
        VIEWS,
        digest(p),
    ):
        raise ValueError("Wrong observation set")
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if not np.array_equal(d["seed"], np.arange(start, start + n)):
        raise ValueError("Bad seed sequence")
    s = (n, len(VIEWS), 64, 64)
    shapes = dict(
        rgb=(*s, 3),
        labels=s,
        swatches=(n, 3, 3),
        yaw=(n,),
        pitch=(n,),
        trace=(n, 20, 6),
        xyz=(n, 3, 3),
        pick=(n, 3),
    )
    for k, shape in shapes.items():
        if d[k].shape != shape or not np.isfinite(d[k]).all():
            raise ValueError(f"Invalid {k}")
    if any(d[k].dtype != np.uint8 for k in ("rgb", "labels", "swatches")) or d["labels"].max() > 3:
        raise ValueError("Expected sensor and label bytes")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="+", choices=PARTITIONS)
    parser.add_argument("--root", default="runs/v3")
    args = parser.parse_args()
    for split in args.sets:
        collect(split, args.root)
