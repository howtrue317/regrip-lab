"""Extract region statistics and camera-local projection for calibration and routing."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..data import digest, save_npz, write_json
from ..geometry import project_mask

FEATURES = 28


def describe(p, yaw, pitch, trace):
    """Centroid, spatial moments and conservative support, in local camera coordinates."""
    mask = p >= 0.5
    n = int(mask.sum())
    raw, g = project_mask(mask, yaw, pitch, trace)
    if n < 7:
        raw = np.zeros(2)
    area = float(p.sum())
    x = np.zeros(FEATURES, np.float32)
    x[:14] = g
    x[14:19] = [n / 200, area / 200, float(p.max()), (p > 0.95).sum() / 200, (p > 0.05).sum() / 200]
    if n >= 7:
        row, col = np.nonzero(mask)
        u, v = col - col.mean(), row - row.mean()
        w, h = np.ptp(col) + 1, np.ptp(row) + 1
        x[19:] = [
            n / (w * h),
            np.mean(u * v) / 25,
            np.mean(u**3) / 125,
            np.mean(v**3) / 125,
            len(np.unique(col)) / w,
            len(np.unique(row)) / h,
            p[mask].mean(),
            np.sum(np.abs(u) > 9) / n,
            np.sum(np.abs(v) > 9) / n,
        ]
    return raw, x, n


def cache(root, split, threads=3):
    import torch

    from ..learning import configure
    from .collect import load
    from .segment import infer, read
    from .world import VIEWS

    configure(0)
    torch.set_num_threads(threads)
    net = read()
    data = load(split, root)
    raw = np.empty((len(data["seed"]), 3, len(VIEWS), 2), float)
    x = np.empty((*raw.shape[:3], FEATURES), np.float32)
    counts = np.empty(raw.shape[:3], np.int32)
    chip = data["swatches"].reshape(-1, 3)
    for k, angle in enumerate(VIEWS):
        images = np.repeat(data["rgb"][:, k], 3, axis=0)
        prob = infer(net, images, chip)
        for index, p in enumerate(prob):
            i, j = divmod(index, 3)
            raw[i, j, k], x[i, j, k], counts[i, j, k] = describe(
                p, data["yaw"][i], data["pitch"][i], data["trace"][i]
            )
        print(split, "estimated view", angle, flush=True)
    path = Path(root) / "stats" / f"{split}.npz"
    save_npz(path, x=x, raw=raw, counts=counts, seed=data["seed"])
    write_json(
        path.with_suffix(".json"),
        dict(
            split=split,
            sha256=digest(path),
            grounder=digest("examples/target/grounder.npz"),
            inputs=digest(Path(root) / "obs" / f"{split}.npz"),
        ),
    )


def load_stats(root, split, d):
    path = Path(root) / "stats" / f"{split}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    expected = (
        split,
        digest(path),
        digest("examples/target/grounder.npz"),
        digest(Path(root) / "obs" / f"{split}.npz"),
    )
    if tuple(meta[k] for k in ("split", "sha256", "grounder", "inputs")) != expected:
        raise ValueError("Region inputs changed")
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(d["seed"], z["seed"]) or z["x"].shape != (
            len(d["seed"]),
            3,
            4,
            FEATURES,
        ):
            raise ValueError("Invalid region cache")
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sets", nargs="+")
    p.add_argument("--root", default="runs/v3")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    for split in args.sets:
        cache(args.root, split, args.threads)
