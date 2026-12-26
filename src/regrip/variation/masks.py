"""Train on simulated visible pixels only. No object IDs are used at inference."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data import digest, save_npz, write_json
from ..learning import configure
from .scenes import TRAINING, load

SEED = 7821
EPOCHS = 12


class PixelNet(nn.Module):
    """Fine edges + a strided context branch. No pretraining, depth or coordinates."""

    def __init__(self):
        super().__init__()
        self.edges = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.context = nn.Sequential(
            nn.Conv2d(8, 12, 3, padding=1, stride=2),
            nn.ReLU(),
            nn.Conv2d(12, 16, 3, padding=1, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 12, 3, padding=1),
            nn.ReLU(),
        )
        self.decode = nn.Sequential(nn.Conv2d(20, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 1, 1))

    def forward(self, rgb):
        x = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        edge = self.edges(x)
        y = F.interpolate(
            self.context(edge), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.decode(torch.cat([edge, y], dim=1)).squeeze(1)


def cube(rgb):
    """Five bits per channel, avoiding overflow on uint8."""
    r, g, b = np.moveaxis(rgb, -1, 0).astype(np.int32) >> 3
    return r * 1024 + g * 32 + b


def codebook(rgb, mask):
    """A compact per-color control. Use class counts and one pseudocount."""
    idx = cube(rgb)
    fg = np.bincount(idx[mask], minlength=32768)
    total = np.bincount(idx.ravel(), minlength=32768)
    return ((fg + 1) / (total + 2)).astype(np.float32)


def loss(logits, target):
    prob = logits.sigmoid()
    dice = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
    return dice + F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=logits.new_tensor(4.0)
    )


def fit(data, folder, threads=3, *, split="mount"):
    if split not in TRAINING or threads < 1:
        raise ValueError("Expected a training partition and a positive thread count")
    configure(SEED)
    torch.set_num_threads(threads)
    d = load(data, split)
    rgb = np.concatenate([d["warm"], d["repaint"]])
    mask = np.concatenate([d["mask"]] * 2)
    lut = codebook(rgb, mask)
    x = torch.from_numpy(rgb)
    y = torch.from_numpy(mask).float()
    net = PixelNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0003)
    curve = []
    for epoch in range(EPOCHS):
        total = 0.0
        for ix in torch.randperm(len(x)).split(48):
            opt.zero_grad(set_to_none=True)
            current = loss(net(x[ix]), y[ix])
            current.backward()
            opt.step()
            total += current.item() * len(ix)
        scheduler.step()
        curve.append(total / len(x))
        print(f"{epoch + 1:02d} of {EPOCHS} · loss {curve[-1]:.5f}", flush=True)
    folder = Path(folder)
    path = folder / "visible.npz"
    save_npz(path, table=lut, **{k: v.contiguous().numpy() for k, v in net.state_dict().items()})
    write_json(
        folder / "visible.json",
        dict(
            seed=SEED,
            epochs=EPOCHS,
            threads=threads,
            parameters=sum(p.numel() for p in net.parameters()),
            scenes=len(d["warm"]),
            views=len(x),
            loss=curve,
            training_sha256=digest(Path(data) / f"{split}.npz"),
            sha256=digest(path),
        ),
    )


def read(folder):
    path = Path(folder) / "visible.npz"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if digest(path) != meta["sha256"]:
        raise ValueError("Pixel model checksum mismatch")
    net = PixelNet()
    with np.load(path, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
        lut = z["table"]
    return net.eval(), lut


@torch.inference_mode()
def probabilities(net, rgb):
    if rgb.ndim != 4 or rgb.shape[1:] != (64, 64, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 64x64 RGB bytes")
    return torch.cat([net(x).sigmoid() for x in torch.from_numpy(rgb).split(64)]).numpy()
