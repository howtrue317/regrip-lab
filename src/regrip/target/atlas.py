"""Read back the released sensor bank and build lossless sprite sheets for offline use."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..data import digest, write_json
from ..learning import configure
from .collect import load
from .policy import TargetPolicy
from .retrieval import read_records
from .router import VIEWS
from .segment import infer

COLS = 10
BLOCK = 100
PALETTE = np.array([[16, 31, 49], [109, 227, 196], [254, 172, 83], [165, 143, 252]], np.uint8)


def render(root=Path(".")):
    import torch

    configure(0)
    base = root / "examples/target"
    out = root / "docs/media/targets"
    out.mkdir(parents=True, exist_ok=True)
    res = root / "results/target"
    policy = TargetPolicy(root)
    d = load("test", base)
    rows = read_records(res / "test.csv")
    views = read_records(res / "test_views.csv")
    branches = {
        (r["seed"], r["query"], r["method"]): r for r in read_records(res / "test_branches.csv")
    }
    torch.set_num_threads(4)
    predicted = []
    for k in range(len(VIEWS)):
        x = np.repeat(d["rgb"][:, k], 3, axis=0)
        y = infer(policy.grounder, x, d["swatches"].reshape(-1, 3)) >= 0.5
        if not np.array_equal(y.sum((1, 2)), [int(r[f"n{k}"]) for r in views]):
            raise ValueError("Prediction area changed")
        predicted.append(y)
    masks = np.stack(predicted, axis=1)
    gt = (d["labels"][:, None] == np.arange(1, 4)[None, :, None, None, None]).reshape(masks.shape)
    layers = np.where(masks, np.where(gt, 1, 2), np.where(gt, 3, 0)).astype(np.uint8)
    torch.set_num_threads(1)
    totals = [0, 0]
    for q, r in enumerate(rows):
        i, j = divmod(q, 3)
        calls = []

        def get_view(angle):
            calls.append(VIEWS.index(angle))
            return d["rgb"][i, calls[-1]]

        state = policy.decide(
            d["rgb"][i, 0], d["swatches"][i, j], d["yaw"][i], d["pitch"][i], d["trace"][i], get_view
        )
        expected = [] if r["active_request"] == "0" else [int(r["active_request"])]
        branch = branches[r["seed"], r["query"], r["active"]]
        if calls != expected or not np.array_equal(
            state.action_mm, [float(branch["dx"]), float(branch["dy"])]
        ):
            raise ValueError(f"Callback or action mismatch at query {q}")
        totals[0] += len(calls)
        totals[1] += int(state.chosen.view != 0)
    print("Live API matches", len(rows), "actions", *totals, flush=True)
    files = {}
    for i in range(0, len(d["seed"]), BLOCK):
        for name, frames in (
            ("rgb", d["rgb"][i : i + BLOCK]),
            ("mask", PALETTE[layers[3 * i : 3 * (i + BLOCK)]]),
        ):
            tiles = frames.reshape(-1, COLS, 4, 64, 64, 3).transpose(0, 3, 1, 2, 4, 5)
            sheet = tiles.reshape(-1, COLS * 4 * 64, 3)
            file = out / f"{name}-{i // BLOCK:02d}.png"
            Image.fromarray(sheet).save(file, compress_level=7)
            files[file.name] = digest(file)
    write_json(
        out / "atlas.json",
        dict(
            sheets=files,
            cols=COLS,
            layouts=BLOCK,
            live_actions=len(rows),
            live_reads=totals[0],
            live_swaps=totals[1],
        ),
    )


if __name__ == "__main__":
    render()
