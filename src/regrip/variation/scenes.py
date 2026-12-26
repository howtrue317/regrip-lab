"""Counterfactual lighting/paint changes after the probe, with identical saved physics."""

import colorsys
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from ..data import digest, save_npz, write_json
from ..protocol import GROUPS, Case, make_case
from ..sim import Cell
from ..vision import Camera


@dataclass(frozen=True)
class Partition:
    parent: str
    start: int
    n: int
    widths: tuple[int, ...]


@dataclass(frozen=True)
class MissedClose(Case):
    """Combine the original pose error with a second fault on the first close."""

    @property
    def open_loop_fault(self):
        return True


# Training variants intentionally share physics. All other IDs are disjoint.
TRAINING = ("fit", "mount", "pad")
PARTITIONS = {
    **{key: Partition("train", 12000, 1536, (20, 34, 50, 60)) for key in TRAINING},
    "dev": Partition("shift", 12000, 384, (22, 36, 50, 62)),
    "stress": Partition("shift", 36000, 1200, (18, 38, 50, 64)),
    "regular": Partition("train", 36000, 600, (50,)),
    "shifted": Partition("shift", 48000, 600, (50,)),
    "compound": Partition("shift", 60000, 600, (24, 42, 56, 66)),
}
PALETTE = {
    "blue": (0.12, 0.38, 0.95),
    "leaf": (0.27, 0.80, 0.14),
    "violet": (0.65, 0.16, 0.93),
    "silver": (0.82, 0.82, 0.82),
    "teal": (0.08, 0.73, 0.66),
    "pink": (0.97, 0.32, 0.64),
}


def case_at(split, i):
    p = PARTITIONS[split]
    if not 0 <= i < p.n:
        raise ValueError("Case index out of partition")
    case = make_case(p.parent, p.start + i)
    group = i % len(GROUPS)
    wi = i // len(GROUPS) % len(p.widths)
    width = p.widths[wi]
    # Paint rotation balances hues across fault types and widths (within one sample).
    if split in (*TRAINING, "compound"):
        if split == "compound":
            case = MissedClose(**vars(case))
        if split in ("mount", "pad"):
            view = np.random.default_rng([case.seed, 903])
            case = replace(case, yaw=view.uniform(-18, 18), pitch=view.uniform(-12, 12))
        rng = np.random.default_rng([case.seed, 902])
        tint = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.05, 1), rng.uniform(0.55, 1.0))
        return case, width, "random", tint
    idx = (i // (len(GROUPS) * len(p.widths)) + group + wi) % len(PALETTE)
    name = tuple(PALETTE)[idx]
    return case, width, name, PALETTE[name]


class BlockCell(Cell):
    """Vary only the object's Y width. Recompile box inertia and collision bounds."""

    def __init__(self, width):
        if not 16 <= width <= 70:
            raise ValueError("Width outside this study")
        super().__init__()
        self.width = width
        if width == 50:
            return
        # Joint and body ordering, start pose, mass, X and Z dimensions stay fixed.
        spec = mj.MjSpec.from_file(self.env.fullpath)
        spec.geom("object0").size[1] = width / 2000
        model = spec.compile()
        if (model.nq, model.nv, model.nbody, model.ngeom) != (
            self.model.nq,
            self.model.nv,
            self.model.nbody,
            self.model.ngeom,
        ):
            raise RuntimeError("Unexpected topology after width change")
        # Gymnasium-Robotics resets the mocap weld offset during _env_setup.
        # mj_resetData does not reset this *model* state on the fresh compile.
        model.eq_data[:] = self.model.eq_data
        self.model = self.env.model = self.env.mujoco_renderer.model = model
        self.data = self.env.data = self.env.mujoco_renderer.data = mj.MjData(model)
        self._style()


def photograph(cell, cam, tint):
    """Only the appearance changes. Restore paint even if the renderer fails."""
    paint = cell.model.geom("object0").rgba
    old = paint.copy()
    try:
        paint[:3] = tint
        return cam.observe(cell)
    finally:
        paint[:] = old


def label_mask(cell, cam):
    """Privileged pixel IDs for training and retrospective IoU only."""
    cam.renderer.enable_segmentation_rendering()
    try:
        seg = cam.observe(cell)
    finally:
        cam.renderer.disable_segmentation_rendering()
    return (seg[:, :, 0] == cell.model.geom("object0").id) & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)


def collect(split, folder):
    spec = PARTITIONS[split]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for width in spec.widths:
        with ExitStack() as stack:
            cell = stack.enter_context(BlockCell(width))
            cam = stack.enter_context(Camera(cell))
            for i in range(spec.n):
                case, w, color, tint = case_at(split, i)
                if w != width:
                    continue
                cell.reset(case)
                cp = cell.probe()
                if split in ("pad", "compound"):
                    rng = np.random.default_rng([case.seed, 904])
                    cell.model.site("target0").rgba[:3] = colorsys.hsv_to_rgb(
                        rng.random(), 0.88, 0.90
                    )
                obs = dict(
                    row=i,
                    seed=case.seed,
                    group=case.group,
                    width=w,
                    color=color,
                    trace=cell.history(),
                    warm=cam.observe(cell),
                    mask=label_mask(cell, cam),
                )
                if split in (*TRAINING, "dev", "stress", "compound"):
                    obs["repaint"] = photograph(cell, cam, tint)
                if not np.array_equal(cell.obs, cp.observation):
                    raise ValueError("Observation changed during capture")
                rows.append(obs)
        print(split, width, "mm", len(rows), "of", spec.n, flush=True)
    rows.sort(key=lambda item: item["row"])
    dest = folder / f"{split}.npz"
    save_npz(dest, **{k: np.asarray([r[k] for r in rows]) for k in rows[0]})
    write_json(dest.with_suffix(".json"), dict(split=split, n=spec.n, sha256=digest(dest)))


def load(folder, split):
    import json

    f = Path(folder) / f"{split}.npz"
    meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
    p = PARTITIONS[split]
    if meta["split"] != split or meta["n"] != p.n or digest(f) != meta["sha256"]:
        raise ValueError("Capture provenance mismatch")
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if ("repaint" in d) != (split in (*TRAINING, "dev", "stress", "compound")):
        raise ValueError("Wrong number of appearances")
    for view in ("warm", "repaint"):
        if view in d and (d[view].shape != (p.n, 64, 64, 3) or d[view].dtype != np.uint8):
            raise ValueError("Expected RGB bytes")
    if (
        d["trace"].shape != (p.n, 20, 6)
        or not np.isfinite(d["trace"]).all()
        or d["mask"].shape != (p.n, 64, 64)
        or d["mask"].dtype != np.bool_
        or not np.array_equal(d["row"], np.arange(p.n))
    ):
        raise ValueError("Incomplete observations")
    for i in range(p.n):
        case, width, color, _ = case_at(split, i)
        if (case.seed, width, color, case.group) != (
            d["seed"][i],
            d["width"][i],
            d["color"][i],
            d["group"][i],
        ):
            raise ValueError("Row order, width, or scene mismatch")
    return d
