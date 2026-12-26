"""Matched camera observations for a 2 × 2 × 2 intervention, plus two clean controls."""

import colorsys
import json
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from ..data import digest, save_npz, write_json
from ..protocol import make_case
from ..vision import Camera
from .scenes import BlockCell, MissedClose, Partition

DESIGN = {
    "train": Partition("shift", 66000, 2400, (20, 34, 50, 60)),
    "dev": Partition("shift", 72000, 200, (22, 36, 50, 62)),
    "factor": Partition("shift", 78000, 600, (24, 42, 56, 66)),
    "regular": Partition("train", 78000, 600, (50,)),
    "shifted": Partition("shift", 84000, 600, (50,)),
}
VIEWS = ("warm", "warm_marker", "color", "color_marker")
CLEAN = ("regular", "shifted")
EVAL = ("factor", *CLEAN)


@dataclass(frozen=True)
class Trial:
    pose: int
    hand: str
    case: object
    width: int
    color: tuple
    marker: tuple


def trial(split, i, hand):
    p = DESIGN[split]
    if not 0 <= i < p.n:
        raise ValueError("Index outside factorial split")
    if split in CLEAN:
        if hand != "stock":
            raise ValueError("Expected stock probe")
        return Trial(i, hand, make_case(p.parent, p.start + i), 50, (), ())
    # Skip the original open-only stratum. Cross command with every other pose.
    index = i // 5 * 6 + (0, 2, 3, 4, 5)[i % 5]
    case = make_case(p.parent, p.start + index)
    width = p.widths[i // 5 % 4]
    if hand == "open":
        case = MissedClose(**vars(case))
    elif hand != "close":
        raise ValueError("Expected open or close")
    rng = np.random.default_rng([case.seed, 1409])
    if split == "train":
        case = replace(case, yaw=rng.uniform(-18, 18), pitch=rng.uniform(-12, 12))
    color = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.05, 1.0), rng.uniform(0.55, 1.0))
    marker = colorsys.hsv_to_rgb(rng.random(), 0.88, 0.90)
    return Trial(i, hand, case, width, color, marker)


def design(split):
    for i in range(DESIGN[split].n):
        hands = ("close", "open")
        if split == "train":
            hands = (hands[i // 20 % 2],)
        elif split in CLEAN:
            hands = ("stock",)
        for h in hands:
            yield trial(split, i, h)


def views(split):
    if split == "train":
        return ("warm_marker", "color_marker")
    return ("warm",) if split in CLEAN else VIEWS


def colors(cell, t, view):
    if view not in VIEWS:
        raise ValueError("Unknown sensor view")
    cell.model.geom("object0").rgba[:3] = t.color if view.startswith("color") else t.case.tint
    cell.model.site("target0").rgba[:3] = (
        t.marker if view.endswith("_marker") else (0.11, 0.9, 0.73)
    )


def classes(cell, cam):
    """Labels only. Object and goal are distinct MuJoCo object types."""
    cam.renderer.enable_segmentation_rendering()
    try:
        seg = cam.observe(cell)
    finally:
        cam.renderer.disable_segmentation_rendering()
    obj = (seg[:, :, 0] == cell.model.geom("object0").id) & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
    site = (seg[:, :, 0] == cell.model.site("target0").id) & (seg[:, :, 1] == mj.mjtObj.mjOBJ_SITE)
    return obj.astype(np.uint8) + 2 * site.astype(np.uint8)


def collect(folder, split):
    folder = Path(folder)
    rows = []
    trials = list(design(split))
    for w in DESIGN[split].widths:
        with BlockCell(w) as cell, Camera(cell) as cam:
            for t in trials:
                if t.width != w:
                    continue
                cell.reset(t.case)
                cp = cell.probe()
                row = dict(
                    pose=t.pose,
                    hand=t.hand,
                    seed=t.case.seed,
                    width=w,
                    group=t.case.group,
                    trace=cell.history(),
                    labels=classes(cell, cam),
                )
                for v in views(split):
                    colors(cell, t, v)
                    if split == "train" and v == "color_marker":
                        rng = np.random.default_rng([t.case.seed, 1410])
                        cell.model.site("target0").rgba[:3] = colorsys.hsv_to_rgb(
                            rng.random(), 0.88, 0.90
                        )
                    row[v] = cam.observe(cell)
                if not np.array_equal(cp.observation, cell.obs):
                    raise ValueError("Rendering changed the probe")
                rows.append(row)
            print(split, w, "mm", len(rows), "probes", flush=True)
    rows.sort(key=lambda r: (r["pose"], r["hand"]))
    path = folder / f"{split}.npz"
    save_npz(path, **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
    write_json(
        path.with_suffix(".json"),
        dict(
            split=split,
            probes=len(rows),
            poses=DESIGN[split].n,
            views=views(split),
            sha256=digest(path),
        ),
    )


def load(folder, split):
    path = Path(folder) / f"{split}.npz"
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    trials = list(design(split))
    n = len(trials)
    if (
        digest(path) != info["sha256"]
        or info["split"] != split
        or info["probes"] != n
        or info["poses"] != DESIGN[split].n
        or info["views"] != list(views(split))
    ):
        raise ValueError("Mismatched factorial capture")
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for v in views(split):
        if d[v].shape != (n, 64, 64, 3) or d[v].dtype != np.uint8:
            raise ValueError("Invalid view")
    if (
        d["trace"].shape != (n, 20, 6)
        or not np.isfinite(d["trace"]).all()
        or d["labels"].shape != (n, 64, 64)
        or not np.isin(d["labels"], (0, 1, 2)).all()
    ):
        raise ValueError("Trace or segmentation mismatch")
    for i, t in enumerate(trials):
        if (t.pose, t.hand, t.case.seed, t.width, t.case.group) != tuple(
            d[k][i] for k in ("pose", "hand", "seed", "width", "group")
        ):
            raise ValueError("Wrong pose, probe or group")
    return d
