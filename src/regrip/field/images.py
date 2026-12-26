"""Read UR5-Fail in memory. Filenames can reveal targets and never reach a classifier."""

import hashlib
import io
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ..data import digest, write_json
from .sources import DINO, SOURCES, ensure

N = {"train": 400, "val": 30, "test": 140}
SIDE, DIM = 224, 384
VERSION = "ur5-rgb224-full-dinov2s-v1"


def pixel_key(rgb):
    return hashlib.sha256(np.asarray(rgb.shape, dtype="<u4").tobytes() + rgb.tobytes()).hexdigest()


def image_bank(archive, names):
    """Decode only requested regular PNGs. Neither extract tar paths nor follow links."""
    needed = set(names)
    bank, lookup = {}, {}
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if item.name not in needed:
                continue
            if item.name in lookup or not item.isfile() or not 0 < item.size <= 4_194_304:
                raise ValueError("Duplicate, non-file or oversized input")
            with Image.open(io.BytesIO(tar.extractfile(item).read()), formats=["PNG"]) as im:
                if im.width > 1024 or im.height > 1024:
                    raise ValueError("Oversized image")
                rgb = im.convert("RGB")
                key = pixel_key(np.asarray(rgb))
                lookup[item.name] = key
                if key not in bank:
                    bank[key] = np.asarray(rgb.resize((SIDE, SIDE), Image.Resampling.BICUBIC))
    if lookup.keys() != needed:
        raise ValueError(f"Missing {len(needed - lookup.keys())} referenced images")
    return bank, lookup


def frames(folder, split):
    lines = (folder / "metadata_execution.jsonl").read_text(encoding="utf8").splitlines()
    paths = [json.loads(line)["images"] for line in lines]
    if len(paths) != N[split] or any(len(p) != 6 for p in paths):
        raise ValueError("Expected one ordered pair of three views per example")
    bank, lookup = image_bank(folder / "records.tar.gz", [p for row in paths for p in row])
    keys = sorted(bank)
    index = {key: i for i, key in enumerate(keys)}
    ids = np.array([[index[lookup[p]] for p in row] for row in paths], dtype=np.int32)
    return np.stack([bank[k] for k in keys]), np.asarray(keys), ids.reshape(-1, 2, 3)


def metadata(folder, split):
    rows = [
        json.loads(line)
        for line in (folder / "metadata_execution.jsonl").read_text(encoding="utf8").splitlines()
    ]
    if len(rows) != N[split] or any(r["execution_reward"] not in (0, 1) for r in rows):
        raise ValueError("Invalid execution targets")
    y = np.array([1 - r["execution_reward"] for r in rows], dtype=int)
    return y, np.array([r["taskvar"] for r in rows])


def fingerprint(split):
    return "|".join([VERSION, SOURCES[DINO]["revision"], SOURCES["ur5-" + split]["revision"]])


def prepare(root, split, *, batch_size=16, threads=4, fetch=False):
    """Export per-image features without fitting on any split. No online model code."""
    if batch_size <= 0 or threads <= 0:
        raise ValueError("Batch size and thread count must be positive")
    import torch
    from transformers import Dinov2Model

    model_dir = ensure(root, DINO, fetch=fetch)
    folder = ensure(root, "ur5-" + split, fetch=fetch)
    config = json.loads((model_dir / "preprocessor_config.json").read_text(encoding="utf8"))
    rgb, keys, ids = frames(folder, split)
    torch.set_num_threads(threads)
    model = Dinov2Model.from_pretrained(
        str(model_dir),
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()
    mean = torch.tensor(config["image_mean"]).view(1, 3, 1, 1)
    std = torch.tensor(config["image_std"]).view(1, 3, 1, 1)
    home = Path(root) / "features"
    home.mkdir(parents=True, exist_ok=True)
    # A failed rebuild should not destroy the previous complete feature bank.
    with TemporaryDirectory(dir=home) as scratch:
        patch_path = Path(scratch) / f"{split}-patch.npy"
        summary_path = Path(scratch) / f"{split}.npz"
        manifest = Path(scratch) / f"{split}.json"
        n = len(keys)
        cls = np.empty((n, DIM), dtype=np.float32)
        patches = np.lib.format.open_memmap(
            patch_path, mode="w+", dtype=np.float16, shape=(n, 256, DIM)
        )
        print(f"UR5 {split}: {len(ids)} examples, {n} unique RGB inputs", flush=True)
        with torch.inference_mode():
            for i in range(0, n, batch_size):
                region = slice(i, i + batch_size)
                b = torch.from_numpy(rgb[region]).permute(0, 3, 1, 2).float()
                hidden = model(pixel_values=(b / 255.0 - mean) / std).last_hidden_state
                if not torch.isfinite(hidden).all():
                    raise FloatingPointError("Non-finite encoder output")
                cls[region] = hidden[:, 0].numpy()
                patches[region] = torch.nn.functional.normalize(hidden[:, 1:], dim=-1).numpy()
                if i % (batch_size * 20) == 0:
                    print(f"  {min(i + batch_size, n)}/{n}", flush=True)
        patches.flush()
        del patches
        low = rgb.reshape(n, 16, 14, 16, 14, 3).mean(axis=(2, 4)).astype(np.float32)
        np.savez(summary_path, cls=cls, rgb=low, keys=keys, ids=ids, version=fingerprint(split))
        entries = (patch_path, summary_path)
        write_json(manifest, {p.name: digest(p) for p in entries})
        for path in (*entries, manifest):
            path.replace(home / path.name)
    print(f"UR5 {split}: features ready", flush=True)


def cached(root, split):
    home = Path(root) / "features"
    if split not in N:
        raise ValueError("Invalid UR5 split")
    manifest = home / f"{split}.json"
    if not manifest.is_file():
        raise ValueError("No feature manifest. Run field-prepare for this split.")
    records = json.loads(manifest.read_text(encoding="utf8"))
    for name in (f"{split}.npz", f"{split}-patch.npy"):
        if not (home / name).is_file() or records.get(name) != digest(home / name):
            raise ValueError("Damaged feature bank. Rebuild with field-prepare.")
    with np.load(home / f"{split}.npz", allow_pickle=False) as z:
        if str(z["version"]) != fingerprint(split):
            raise ValueError("Rebuild the UR5 cache with field-prepare")
        data = {k: z[k] for k in ("cls", "rgb", "keys", "ids")}
    data["patch"] = np.load(home / f"{split}-patch.npy", mmap_mode="r", allow_pickle=False)
    if data["patch"].shape != (len(data["keys"]), 256, DIM):
        raise ValueError("Invalid local patch bank")
    return data
