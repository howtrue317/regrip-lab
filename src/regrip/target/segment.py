"""Predict visible target and non-target pixels from one material swatch and one RGB frame."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data import digest, save_npz, write_json
from ..learning import configure
from ..variation.semantic import block

SEED = 441023
EPOCHS = 14
BATCH = 48


def opponent(rgb):
    return F.normalize(rgb - rgb.mean(-1, keepdim=True), dim=-1, eps=1e-3)


def channels(rgb, chip):
    """Separate brightness, normalized chromaticity and hue disagreement."""
    frame = rgb.float() / 255.0
    color = chip[:, None, None, :].float() / 255.0
    chroma = frame / frame.amax(-1, keepdim=True).clamp_min(0.03)
    swatch = color / color.amax(-1, keepdim=True).clamp_min(0.03)
    diff = (chroma - swatch).abs().amax(-1, keepdim=True)
    hue = (opponent(frame) - opponent(color)).abs().amax(-1, keepdim=True)
    return torch.cat(
        (
            2 * frame - 1,
            2 * color.expand_as(frame) - 1,
            torch.exp(-15 * diff),
            torch.exp(-18 * hue),
            diff,
            hue,
        ),
        -1,
    ).permute(0, 3, 1, 2)


class Grounder(nn.Module):
    """The prompt is repeated spatially. No coordinates or arrangement priors are supplied."""

    def __init__(self):
        super().__init__()
        self.local = block(10, 10)
        self.context = nn.Sequential(
            block(10, 14, 2), block(14, 20, 2), block(20, 20), block(20, 12)
        )
        self.head = nn.Sequential(block(22, 10), nn.Conv2d(10, 3, 1))

    def forward(self, rgb, chip):
        e = self.local(channels(rgb, chip))
        y = F.interpolate(self.context(e), size=(64, 64), mode="bilinear", align_corners=False)
        return self.head(torch.cat((e, y), 1))


def loss(logits, y):
    ce = F.cross_entropy(logits, y, weight=logits.new_tensor([1.0, 5.0, 2.0]))
    p = logits.softmax(1)[:, 1]
    is_target = (y == 1).float()
    dice = 1 - (2 * (p * is_target).sum() + 1) / (p.sum() + is_target.sum() + 1)
    return ce + dice


def fit(root, out, threads):
    from .collect import load

    if threads < 1:
        raise ValueError("Expected a positive thread count")
    configure(SEED)
    torch.set_num_threads(threads)
    d = load("train", root)
    x, y, sw = [torch.from_numpy(d[k]) for k in ("rgb", "labels", "swatches")]
    model = Grounder().to(memory_format=torch.channels_last)
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS, eta_min=0.00025)
    gen = torch.Generator().manual_seed(SEED + 1)
    curve = []
    n = len(x) * 3
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for batch in torch.randperm(n, generator=gen).split(BATCH):
            i = batch // 3
            query = batch % 3
            view = torch.randint(0, 6, size=i.shape, generator=gen).sub(2).clamp_min(0)
            labels = y[i, view]
            target = labels == query[:, None, None] + 1
            truth = torch.where(target, 1, 2 * (labels != 0).long())
            optim.zero_grad(set_to_none=True)
            L = loss(model(x[i, view], sw[i, query]), truth)
            L.backward()
            optim.step()
            total += L.item() * len(i)
        schedule.step()
        curve.append(total / n)
        print("target", epoch + 1, "of", EPOCHS, "loss", round(total / n, 6), flush=True)
    path = Path(out) / "grounder.npz"
    save_npz(path, **{k: v.contiguous().numpy() for k, v in model.state_dict().items()})
    write_json(
        path.with_suffix(".json"),
        dict(
            seed=SEED,
            epochs=EPOCHS,
            batch=BATCH,
            threads=threads,
            layouts=len(x),
            queries_per_epoch=n,
            loss=curve,
            training_sha256=digest(Path(root) / "obs/train.npz"),
            sha256=digest(path),
            parameters=sum(p.numel() for p in model.parameters()),
        ),
    )


def read(root=Path(".")):
    path = Path(root) / "examples/target/grounder.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["sha256"] != digest(path):
        raise ValueError("Unrecognized grounder")
    net = Grounder()
    with np.load(path, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
    return net.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def infer(net, rgb, swatches):
    if (
        rgb.ndim != 4
        or rgb.shape[1:] != (64, 64, 3)
        or swatches.shape != (len(rgb), 3)
        or rgb.dtype != np.uint8
        or swatches.dtype != np.uint8
        or len(rgb) < 1
    ):
        raise ValueError("Expected paired byte RGB frames and swatches")
    x = torch.from_numpy(np.ascontiguousarray(rgb))
    c = torch.from_numpy(np.ascontiguousarray(swatches))
    return torch.cat(
        [net(a, b).softmax(1)[:, 1] for a, b in zip(x.split(BATCH), c.split(BATCH), strict=True)]
    ).numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="runs/v3")
    p.add_argument("--out", default="examples/target")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    fit(args.root, args.out, args.threads)
