"""Encode full RGB frames only. No candidate masks or bounding boxes during extraction."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ..data import digest, write_json
from ..field.sources import DINO, SOURCES, ensure
from .encode import SETS, SOURCES_BOP, archive, normalize

W, H = 32, 24


def frames(z, key):
    for name in sorted(n for n in z.namelist() if n.endswith("/scene_camera.json")):
        base = name.removesuffix("scene_camera.json")
        # HB includes unused calibration entries. Only actual RGB files count.
        ids = sorted(
            int(Path(n).stem)
            for n in z.namelist()
            if n.startswith(base + "rgb/") and n.endswith(".png")
        )
        if key == "hb":
            reserved = set(np.linspace(0, len(ids) - 1, 100, dtype=int))
            unused = [v for i, v in enumerate(ids) if i not in reserved]
            ids = [unused[i] for i in np.linspace(0, len(unused) - 1, 60, dtype=int)]
        for fid in ids:
            yield (int(base.split("/")[-2]), fid), base


def image(z, name, gray=False):
    import cv2

    arr = cv2.imdecode(
        np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR
    )
    if arr is None:
        raise ValueError("Invalid image data")
    return arr if gray else cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def rgb(z, root, frame):
    return image(z, f"{root}rgb/{frame:06d}.png")


def encode(key, root, model_root, threads):
    import cv2
    import torch
    from transformers import Dinov2Model

    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    model_dir = ensure(model_root, DINO)
    cfg = json.loads((model_dir / "preprocessor_config.json").read_text())
    mean = torch.tensor(cfg["image_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["image_std"]).view(1, 3, 1, 1)
    net = Dinov2Model.from_pretrained(
        str(model_dir), local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    dest = Path(root) / "dense" / (key + ".npy")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp.npy")
    with ZipFile(archive(root, key)) as z, torch.inference_mode():
        items = list(frames(z, key))
        data = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.float16, shape=(len(items), H, W, 384)
        )
        for start in range(0, len(items), 6):
            rows = items[start : start + 6]
            x = np.stack(
                [
                    cv2.resize(rgb(z, base, f), (W * 14, H * 14), interpolation=cv2.INTER_AREA)
                    for (_, f), base in rows
                ]
            )
            batch = torch.from_numpy(x).permute(0, 3, 1, 2).float()
            y = net(pixel_values=(batch / 255.0 - mean) / std).last_hidden_state[:, 1:].numpy()
            if not np.isfinite(y).all():
                raise ValueError("Non-finite patch tokens")
            data[start : start + len(rows)] = normalize(y).reshape(len(rows), H, W, 384)
            if start % 60 == 0:
                print(key, start, "/", len(items), flush=True)
        data.flush()
        del data
    temp.replace(dest)
    meta = dict(
        dataset=key,
        source=SOURCES_BOP[key]["sha256"],
        model=SOURCES[DINO]["revision"],
        frames=[list(k) for k, _ in items],
        grid=[W, H],
        sha256=digest(dest),
    )
    write_json(dest.with_suffix(".json"), meta)
    print(key, "done", len(items), flush=True)


def load(key, root, z):
    path = Path(root) / "dense" / (key + ".npy")
    meta = json.loads(path.with_suffix(".json").read_text())
    keys = {k: i for i, (k, _) in enumerate(frames(z, key))}
    expected = dict(
        dataset=key,
        source=SOURCES_BOP[key]["sha256"],
        model=SOURCES[DINO]["revision"],
        frames=list(map(list, keys)),
        grid=[W, H],
        sha256=digest(path),
    )
    if expected != meta:
        raise ValueError("Invalid patch-token file")
    return np.load(path, mmap_mode="r", allow_pickle=False), keys, meta["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="+", choices=SETS)
    parser.add_argument("--root", default="runs/v3")
    parser.add_argument("--model-root", default="runs/external")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    for name in args.sets:
        encode(name, args.root, args.model_root, args.threads)
