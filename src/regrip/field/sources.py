"""Fetch only explicitly named public data files. Never import code from a dataset."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

SOURCES = json.loads(files("regrip.field").joinpath("sources.json").read_text(encoding="utf8"))
DEFAULT = Path("runs/external")
UR10 = "cluttered_grasp"
DINO = "dinov2-small"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_path(root, key):
    return Path(root) / "source" / key


def verify(path, info):
    if not path.is_file() or path.stat().st_size != info["bytes"] or sha256(path) != info["sha256"]:
        raise ValueError(f"Missing or invalid external asset: {path}. Use field-prepare --fetch.")


def ensure(root, key, *, fetch=False):
    meta = SOURCES[key]
    folder = source_path(root, key)
    prefix = "datasets/" if meta["kind"] == "dataset" else ""
    for name, info in meta["files"].items():
        target = folder / Path(name).name
        if not target.exists() and fetch:
            folder.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{prefix}{meta['repo']}/resolve/{meta['revision']}/{name}"
            print(f"Fetching {key}/{name} ({info['bytes']:,} bytes)", flush=True)
            with NamedTemporaryFile(dir=folder, delete=False) as f:
                staging = Path(f.name)
            try:
                with urlopen(url, timeout=120) as response, staging.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        if output.tell() + len(chunk) > info["bytes"]:
                            raise ValueError(f"Unexpected length for {name}")
                        output.write(chunk)
                verify(staging, info)
                staging.replace(target)
            finally:
                staging.unlink(missing_ok=True)
        else:
            verify(target, info)
    return folder
