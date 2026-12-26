"""Local DINOv2 encoding for the independent T-LESS pointing check."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from ..data import digest, write_json
from ..field.sources import DINO, SOURCES, ensure, verify
from .encode import normalize
from .point_rgb import H, W, frames, rgb

SOURCE = dict(
    repo="bop-benchmark/tless",
    revision="5fd309a04476a842d93abfb584fba9ee7caecdf1",
    file="tless_test_primesense_bop19.zip",
    bytes=825276992,
    sha256="1a18f6bbfb5ac4ced8529f7a35225adfed88c0f62ef38067933e2b541ef1d00b",
    license_tag="cc-by-4.0",
)


def archive(root, fetch=False):
    dest = Path(root) / "source" / SOURCE["file"]
    if not dest.exists() and fetch:
        url = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}".format(**SOURCE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            with urlopen(url, timeout=180) as stream, temp.open("wb") as f:
                while data := stream.read(1 << 20):
                    if f.tell() + len(data) > SOURCE["bytes"]:
                        raise ValueError("File exceeded the declared source length")
                    f.write(data)
            verify(temp, SOURCE)
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    verify(dest, SOURCE)
    return dest


def metadata(path, items):
    return dict(
        source=SOURCE,
        model=SOURCES[DINO]["revision"],
        frames=[list(k) for k, _ in items],
        grid=[W, H],
        sha256=digest(path),
    )


def encode(root, model_root, threads, fetch):
    import cv2
    import torch
    from transformers import Dinov2Model

    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    home = ensure(model_root, DINO, fetch=fetch)
    net = Dinov2Model.from_pretrained(
        str(home), local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    processor = json.loads((home / "preprocessor_config.json").read_text())
    mean = torch.tensor(processor["image_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(processor["image_std"]).view(1, 3, 1, 1)
    path = Path(root) / "dense/tless.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npy")
    with ZipFile(archive(root, fetch)) as z, torch.inference_mode():
        items = list(frames(z, "tless"))
        if len(items) != 1000 or len(set(k for k, _ in items)) != len(items):
            raise ValueError("Unexpected frame list")
        data = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.float16, shape=(len(items), H, W, 384)
        )
        for start in range(0, len(items), 6):
            rows = items[start : start + 6]
            batch = np.stack(
                [
                    cv2.resize(rgb(z, base, f), (W * 14, H * 14), interpolation=cv2.INTER_AREA)
                    for (_, f), base in rows
                ]
            )
            x = torch.from_numpy(batch).permute(0, 3, 1, 2).float()
            y = net(pixel_values=(x / 255.0 - mean) / std).last_hidden_state[:, 1:].numpy()
            if not np.isfinite(y).all():
                raise ValueError("Non-finite patch tokens")
            data[start : start + len(rows)] = normalize(y).reshape(len(rows), H, W, 384)
            if start % 120 == 0:
                print("T-LESS RGB", start, "/", len(items), flush=True)
        data.flush()
        del data
    temp.replace(path)
    write_json(path.with_suffix(".json"), metadata(path, items))
    print("Cached all RGB tokens", len(items), flush=True)


def load(root, z):
    path = Path(root) / "dense/tless.npy"
    items = list(frames(z, "tless"))
    meta = metadata(path, items)
    if meta != json.loads(path.with_suffix(".json").read_text()):
        raise ValueError("T-LESS token cache changed")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape != (len(items), H, W, 384):
        raise ValueError("Unexpected DINOv2 token dimensions")
    return data, {k: i for i, (k, _) in enumerate(items)}, dict(items), meta["sha256"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="runs/v3")
    p.add_argument("--model-root", default="runs/external")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    encode(a.root, a.model_root, a.threads, a.fetch)
