"""Local-only BOP RGB encoding. Stream checked archives without extracting members."""

import argparse
import json
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from ..data import digest, save_npz, write_json
from ..field.sources import DINO, SOURCES, ensure

SOURCES_BOP = json.loads(files("regrip.target").joinpath("bop.json").read_text(encoding="utf8"))
SETS = ("lmo", "ycbv", "hope_val", "hb")
SIDE = 224
VERSION = "bop-visible-100-224-v1"


def archive(root, dataset, fetch=False):
    if dataset not in SETS:
        raise ValueError("Expected a labeled BOP partition")
    meta = SOURCES_BOP[dataset]
    target = Path(root) / "source" / meta["file"]

    def check(p):
        if not p.is_file() or p.stat().st_size != meta["bytes"] or digest(p) != meta["sha256"]:
            raise ValueError(f"Archive missing or changed: {p.name}. Check downloads and --fetch.")

    if not target.exists() and fetch:
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/{meta['file']}"
        with NamedTemporaryFile(dir=target.parent, delete=False) as f:
            path = Path(f.name)
        try:
            with urlopen(url, timeout=180) as response, path.open("wb") as stream:
                while b := response.read(1 << 20):
                    if stream.tell() + len(b) > meta["bytes"]:
                        raise ValueError("Unexpected BOP archive length")
                    stream.write(b)
            check(path)
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)
    else:
        check(target)
    return target


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def crop(rgb, mask):
    """A tight visible box and the same pixels with the context masked out."""
    import cv2

    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) <= 0:
        raise ValueError("Empty mask")
    rect = rgb[y : y + h, x : x + w]
    m = mask[y : y + h, x : x + w]
    foreground = np.where(m[..., None] > 0, rect, 127)
    scale = SIDE / max(w, h)
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    a, b = (SIDE - sh) // 2, (SIDE - sw) // 2
    images = np.full((2, SIDE, SIDE, 3), 127, dtype=np.uint8)
    focus = np.zeros((SIDE, SIDE), np.float32)
    focus[a : a + sh, b : b + sw] = cv2.resize((m > 0).astype(np.float32), (sw, sh))
    hist = []
    for i, reg in enumerate((foreground, rect)):
        images[i, a : a + sh, b : b + sw] = cv2.resize(reg, (sw, sh), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(reg, cv2.COLOR_RGB2HSV)
        counts = cv2.calcHist(
            [hsv], [0, 1, 2], None if i else m, [18, 4, 4], [0, 180, 0, 256, 0, 256]
        )
        counts = 2 * counts + np.roll(counts, -1, 0) + np.roll(counts, 1, 0)
        hist.append(normalize(np.sqrt(counts.flatten())))
    return images, np.stack(hist), focus.reshape(16, 14, 16, 14).mean((1, 3)).ravel()


def regions(path, dataset):
    import cv2

    def read(path, mode):
        arr = cv2.imdecode(np.frombuffer(z.read(path), np.uint8), mode)
        if arr is None:
            raise ValueError("Bad image")
        return arr

    with ZipFile(path) as z:
        for name in sorted(n for n in z.namelist() if n.endswith("/scene_gt.json")):
            home = name.removesuffix("scene_gt.json")
            seq = int(home.split("/")[-2])
            gt = json.loads(z.read(name))
            infos = json.loads(z.read(home + "scene_gt_info.json"))
            frames = sorted(gt, key=int)
            if dataset == "hb":
                idxs = np.linspace(0, len(frames) - 1, min(len(frames), 100), dtype=int)
                frames = [frames[i] for i in idxs]
            for fid in frames:
                frame = int(fid)
                rgb = read(f"{home}rgb/{frame:06d}.png", cv2.IMREAD_COLOR)[:, :, ::-1].copy()
                for idx, (pose, info) in enumerate(zip(gt[fid], infos[fid], strict=True)):
                    size = info["px_count_visib"]
                    mask = read(f"{home}mask_visib/{frame:06d}_{idx:06d}.png", cv2.IMREAD_GRAYSCALE)
                    # The pinned BOP masks and rasterization metadata can differ by 1–2 px.
                    actual = np.count_nonzero(mask)
                    if (
                        mask.shape != rgb.shape[:2]
                        or abs(actual - size) > 2
                        or (actual >= 100) != (size >= 100)
                    ):
                        raise ValueError("Mask and visible metadata disagree")
                    if actual < 100:
                        continue
                    record = (seq, frame, idx, pose["obj_id"], actual)
                    yield record, info["visib_fract"], *crop(rgb, mask)


def encode(root, dataset, model_root, threads=4, fetch=False):
    import cv2
    import torch
    from transformers import Dinov2Model

    if threads < 1:
        raise ValueError("Expected at least one thread")
    torch.set_num_threads(threads)
    cv2.setNumThreads(1)
    path = archive(root, dataset, fetch)
    checkpoint = ensure(model_root, DINO, fetch=fetch)
    cfg = json.loads((checkpoint / "preprocessor_config.json").read_text())
    mean = torch.tensor(cfg["image_mean"]).reshape(1, 3, 1, 1)
    std = torch.tensor(cfg["image_std"]).reshape(1, 3, 1, 1)
    model = Dinov2Model.from_pretrained(
        str(checkpoint), local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    records, visibility, hsv, vectors, patches = [], [], [], [], []
    queue = []

    @torch.inference_mode()
    def flush():
        if not queue:
            return
        x = torch.from_numpy(np.concatenate([a[0] for a in queue])).permute(0, 3, 1, 2)
        y = model(pixel_values=(x.float() / 255.0 - mean) / std).last_hidden_state.numpy()
        if not np.isfinite(y).all():
            raise FloatingPointError("Invalid features")
        vectors.extend(normalize(y[:, 0]).reshape(len(queue), 2, -1))
        weights = np.stack([a[1] for a in queue])
        patches.extend(normalize((weights[..., None] * normalize(y[::2, 1:])).sum(1)))
        queue.clear()

    for record, vis, images, hist, focus in regions(path, dataset):
        records.append(record)
        visibility.append(vis)
        hsv.append(hist)
        queue.append((images, focus))
        if len(queue) == 12:
            flush()
        if len(records) % 240 == 0:
            print(dataset, len(records), "regions", flush=True)
    flush()
    out = Path(root) / "banks" / (dataset + ".npz")
    save_npz(
        out,
        version=VERSION,
        records=records,
        vis=visibility,
        hsv=hsv,
        cls=vectors,
        patches=patches,
        partition=dataset,
    )
    meta = dict(
        dataset=dataset,
        regions=len(records),
        version=VERSION,
        model=SOURCES[DINO]["revision"],
        archive=SOURCES_BOP[dataset]["sha256"],
        opencv=cv2.__version__,
        torch=torch.__version__,
        sha256=digest(out),
    )
    write_json(out.with_suffix(".json"), meta)
    print(dataset, "done", meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", choices=SETS, nargs="+")
    parser.add_argument("--root", default="runs/v3")
    parser.add_argument("--model-root", default="runs/external")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for dataset in args.sets:
        encode(args.root, dataset, args.model_root, args.threads, args.fetch)
